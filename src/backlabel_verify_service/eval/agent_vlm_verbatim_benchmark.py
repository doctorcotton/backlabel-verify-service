from __future__ import annotations

import asyncio
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from backlabel_verify_service.data.agent_env_config import eval_benchmark_concurrency
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedFieldInput,
    VerificationStatus,
)
from backlabel_verify_service.domain.verification import build_character_diffs
from backlabel_verify_service.observability.api_cache_stats import api_cache_stats
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)

DEFAULT_EVAL_MANIFEST_PATH = Path("eval/agent_vlm_verbatim/manifest.json")
MIN_LIVE_IMAGE_DIMENSION = 32
_REQUEST_ID_PATTERN = re.compile(
    r"(?i)(request[\s_-]*id\s*[:=]\s*)[^)'\"\s,}]+"
)


@dataclass(slots=True, frozen=True)
class BenchmarkSample:
    sample_id: str
    image_path: Path
    field_key: str
    golden_visible_text: str
    expected_text: str
    comparison_rule: ComparisonRule
    expected_status: VerificationStatus
    golden_bounding_box: BoundingBox
    tags: tuple[str, ...]


def _serialize_verification_error(error) -> dict[str, object] | None:
    if error is None:
        return None
    return {
        "code": error.code,
        "message": error.message,
        "retryable": error.retryable,
    }


def _compute_tag_pass_rate(results: list[dict[str, object]], tag: str) -> float:
    tagged_results = [item for item in results if tag in item["tags"]]
    if not tagged_results:
        return 0.0
    passed = [
        item
        for item in tagged_results
        if all([item["recognizedOk"], item["statusOk"], item["diffsOk"], item["diffSpansOk"], item["bboxOk"]])
    ]
    return len(passed) / len(tagged_results)


def _extract_audit_summaries(artifacts) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for artifact in artifacts:
        if artifact.stage_name != "field_provider_matrix":
            continue
        provider_audit = artifact.summary.get("providerAudit") if isinstance(artifact.summary, dict) else None
        if not isinstance(provider_audit, list):
            continue
        for item in provider_audit:
            if isinstance(item, dict):
                rows.append(item)
    return rows


def _extract_pixel_refine_summary(stage_breakdown: list[dict[str, object]]) -> tuple[float, dict[str, int]]:
    total_wall_ms = 0.0
    token_usage = {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0}
    for row in stage_breakdown:
        if row.get("stageName") not in {"field_pixel_refine_crop", "field_pixel_refine_decision"}:
            continue
        total_wall_ms += float(row.get("durationMs") or 0.0)
        token_usage["promptTokens"] += int(row.get("promptTokens") or 0)
        token_usage["completionTokens"] += int(row.get("completionTokens") or 0)
    token_usage["totalTokens"] = token_usage["promptTokens"] + token_usage["completionTokens"]
    return round(total_wall_ms, 3), token_usage


def _group_stage_metrics(metrics: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], dict[str, object]] = {}
    for metric in metrics:
        key = (metric.get("stage_name"), metric.get("provider_name"), metric.get("round_index"))
        entry = grouped.setdefault(
            key,
            {
                "stageName": metric.get("stage_name"),
                "providerName": metric.get("provider_name"),
                "roundIndex": metric.get("round_index"),
                "durationMs": 0.0,
                "promptTokens": 0,
                "completionTokens": 0,
            },
        )
        entry["durationMs"] = float(entry["durationMs"]) + float(metric.get("duration_ms") or 0)
        if metric.get("prompt_tokens") is not None:
            entry["promptTokens"] = int(entry["promptTokens"]) + int(metric["prompt_tokens"])
        if metric.get("completion_tokens") is not None:
            entry["completionTokens"] = int(entry["completionTokens"]) + int(metric["completion_tokens"])
    rows = list(grouped.values())
    rows.sort(key=lambda row: float(row["durationMs"]), reverse=True)
    return [{**row, "durationMs": round(float(row["durationMs"]), 3)} for row in rows]


def _summarize_token_usage(metrics: list[dict[str, object]]) -> dict[str, int]:
    prompt_total = 0
    completion_total = 0
    for metric in metrics:
        if metric.get("prompt_tokens") is not None:
            prompt_total += int(metric["prompt_tokens"])
        if metric.get("completion_tokens") is not None:
            completion_total += int(metric["completion_tokens"])
    return {
        "promptTokens": prompt_total,
        "completionTokens": completion_total,
        "totalTokens": prompt_total + completion_total,
    }


def _summarize_tokens_by_stage(metrics: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, dict[str, int]] = {}
    for metric in metrics:
        stage_name = str(metric.get("stage_name") or "unknown")
        entry = grouped.setdefault(
            stage_name,
            {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0},
        )
        if metric.get("prompt_tokens") is not None:
            entry["promptTokens"] += int(metric["prompt_tokens"])
        if metric.get("completion_tokens") is not None:
            entry["completionTokens"] += int(metric["completion_tokens"])
        entry["totalTokens"] = entry["promptTokens"] + entry["completionTokens"]
    rows = [{"stageName": stage_name, **values} for stage_name, values in grouped.items()]
    rows.sort(key=lambda row: row["totalTokens"], reverse=True)
    return rows


def load_benchmark_manifest(manifest_path: Path | None = None) -> list[BenchmarkSample]:
    path = manifest_path or DEFAULT_EVAL_MANIFEST_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        BenchmarkSample(
            sample_id=item["sampleId"],
            image_path=Path(item["imagePath"]),
            field_key=item["fieldKey"],
            golden_visible_text=item["goldenVisibleText"],
            expected_text=item["expectedText"],
            comparison_rule=ComparisonRule(item["comparisonRule"]),
            expected_status=VerificationStatus(item["expectedStatus"]),
            golden_bounding_box=BoundingBox(**item["goldenBoundingBox"]),
            tags=tuple(item["tags"]),
        )
        for item in payload
    ]


def _read_png_dimensions(image_path: Path) -> tuple[int, int] | None:
    header = image_path.read_bytes()[:24]
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    return width, height


def validate_live_samples(samples: list[BenchmarkSample], *, min_dimension: int = MIN_LIVE_IMAGE_DIMENSION) -> list[str]:
    errors: list[str] = []
    for sample in samples:
        if not sample.image_path.exists():
            errors.append(f"{sample.sample_id}: 图片不存在 {sample.image_path}")
            continue
        dimensions = _read_png_dimensions(sample.image_path)
        if dimensions is None:
            errors.append(f"{sample.sample_id}: 无法读取 PNG 尺寸 {sample.image_path}")
            continue
        width, height = dimensions
        if width < min_dimension or height < min_dimension:
            errors.append(
                f"{sample.sample_id}: 图片尺寸过小 ({width}x{height})，测评集需使用真实背标样本"
            )
    return errors


def resolve_content_type(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    if suffix == ".svg":
        return "image/svg+xml"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    return "image/png"


@traceable_stage("eval_sample", run_type="chain")
async def _run_benchmark_sample(
    *,
    sample: BenchmarkSample,
    service_factory,
    provider_names_for_sample,
    provider_metadata: dict[str, str],
    image_bytes_cache: dict[Path, bytes],
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    bind_run_metadata(
        sampleId=sample.sample_id,
        fieldKey=sample.field_key,
        imagePath=str(sample.image_path),
        providers=provider_names_for_sample(sample) if callable(provider_names_for_sample) else [],
    )
    service = service_factory(sample)
    telemetry = service._use_case.telemetry_recorder
    metrics_offset = len(telemetry.provider_stage_metrics)
    token_offset = len(telemetry.provider_token_usage)
    start = perf_counter()
    file_bytes = image_bytes_cache.get(sample.image_path)
    if file_bytes is None:
        file_bytes = sample.image_path.read_bytes()
        image_bytes_cache[sample.image_path] = file_bytes
    task = await service.submit_agent_verification_task(
        filename=sample.image_path.name,
        file_bytes=file_bytes,
        content_type=resolve_content_type(sample.image_path),
        expected_fields=[
            ExpectedFieldInput(
                field_key=sample.field_key,
                expected_text=sample.expected_text,
                comparison_rule=sample.comparison_rule,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id=sample.sample_id,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)
    elapsed_ms = (perf_counter() - start) * 1000
    stage_metrics = telemetry.provider_stage_metrics[metrics_offset:]
    token_metrics = telemetry.provider_token_usage[token_offset:]
    stage_breakdown = _group_stage_metrics(stage_metrics + token_metrics)
    token_usage = _summarize_token_usage(stage_metrics + token_metrics)

    if finished_task is None or finished_task.verification is None or not finished_task.artifacts:
        return None, {
            "failureType": "task_error",
            "sampleId": sample.sample_id,
            "taskStatus": None if finished_task is None else finished_task.status.value,
            "error": None if finished_task is None else _serialize_verification_error(finished_task.error),
            "elapsedMs": round(elapsed_ms, 3),
            "stageBreakdownMs": stage_breakdown,
            "tokenUsage": token_usage,
        }

    referee_invoked = str(finished_task.verification.items[0].decision_reason).startswith("referee:")
    item = finished_task.verification.items[0]
    prompt_manifest_summary = next(
        artifact.summary
        for artifact in finished_task.artifacts
        if artifact.stage_name == "agent_prompt_manifest"
    )
    audit_summaries = _extract_audit_summaries(finished_task.artifacts)
    audit_events = [
        event
        for summary in audit_summaries
        for event in summary.get("auditEvents", [])
        if isinstance(event, dict)
    ]
    audit_flags = [
        flag
        for summary in audit_summaries
        for flag in summary.get("auditFlags", [])
        if isinstance(flag, dict)
    ]
    unresolved_ambiguities = [
        str(value)
        for summary in audit_summaries
        for value in summary.get("unresolvedAmbiguities", [])
    ]
    ambiguity_triggered = any(bool(summary.get("auditTriggered")) for summary in audit_summaries)
    ambiguity_resolved = ambiguity_triggered and not unresolved_ambiguities
    pixel_refine_wall_ms, pixel_refine_token_usage = _extract_pixel_refine_summary(stage_breakdown)
    expected_diffs = build_character_diffs(sample.expected_text, sample.golden_visible_text)
    recognized_ok = item.recognized_text == sample.golden_visible_text
    status_ok = item.status == sample.expected_status
    diffs_ok = item.diffs == expected_diffs
    diff_spans_ok = (
        item.mismatch_location is None
        if sample.expected_status == VerificationStatus.PASS
        else item.mismatch_location is not None and item.mismatch_location.diff_spans == item.diffs
    )
    bbox_ok = (
        item.mismatch_location is None
        if sample.expected_status == VerificationStatus.PASS
        else item.mismatch_location is not None
        and item.mismatch_location.bounding_box == sample.golden_bounding_box
    )

    sample_ok = all([recognized_ok, status_ok, diffs_ok, diff_spans_ok, bbox_ok])
    failure: dict[str, object] | None = None
    if not sample_ok:
        failure = {
            "failureType": "recognition_mismatch",
            "sampleId": sample.sample_id,
            "goldenVisibleText": sample.golden_visible_text,
            "recognizedText": item.recognized_text,
            "expectedText": sample.expected_text,
            "expectedStatus": sample.expected_status.value,
            "actualStatus": item.status.value,
            "expectedDiffs": expected_diffs,
            "actualDiffs": item.diffs,
            "diffSpans": item.mismatch_location.diff_spans if item.mismatch_location is not None else None,
            "selectedProviderName": item.evidence.provider_name if item.evidence is not None else None,
            "providerNames": provider_names_for_sample(sample) if callable(provider_names_for_sample) else [],
            "elapsedMs": round(elapsed_ms, 3),
            "stageBreakdownMs": stage_breakdown,
            "tokenUsage": token_usage,
            "ambiguityTriggered": ambiguity_triggered,
            "ambiguityResolved": ambiguity_resolved,
            "auditFlags": audit_flags,
            "auditEvents": audit_events,
            "unresolvedAmbiguities": unresolved_ambiguities,
            "pixelRefineWallMs": pixel_refine_wall_ms,
            "pixelRefineTokenUsage": pixel_refine_token_usage,
        }

    result = {
        "sampleId": sample.sample_id,
        "tags": list(sample.tags),
        "recognizedOk": recognized_ok,
        "statusOk": status_ok,
        "diffsOk": diffs_ok,
        "diffSpansOk": diff_spans_ok,
        "bboxOk": bbox_ok,
        "promptManifestDigest": prompt_manifest_summary["manifestDigest"],
        "promptSha256ByName": prompt_manifest_summary.get("promptSha256ByName"),
        "providerNames": provider_names_for_sample(sample) if callable(provider_names_for_sample) else [],
        "model": provider_metadata["model"],
        "baseUrl": provider_metadata["baseUrl"],
        "elapsedMs": round(elapsed_ms, 3),
        "refereeInvoked": referee_invoked,
        "stageBreakdownMs": stage_breakdown,
        "tokenUsage": token_usage,
        "ambiguityTriggered": ambiguity_triggered,
        "ambiguityResolved": ambiguity_resolved,
        "auditFlags": audit_flags,
        "auditEvents": audit_events,
        "unresolvedAmbiguities": unresolved_ambiguities,
        "pixelRefineWallMs": pixel_refine_wall_ms,
        "pixelRefineTokenUsage": pixel_refine_token_usage,
    }
    return result, failure


async def run_prompt_benchmark(
    *,
    samples: list[BenchmarkSample],
    service_factory,
    provider_metadata: dict[str, str],
    provider_names_for_sample,
    concurrency: int | None = None,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    failures: list[dict[str, object]] = []
    results: list[dict[str, object]] = []
    resolved_concurrency = concurrency if concurrency is not None else eval_benchmark_concurrency()
    semaphore = asyncio.Semaphore(max(1, resolved_concurrency))
    image_bytes_cache: dict[Path, bytes] = {}
    api_cache_stats.reset()
    benchmark_started = perf_counter()
    all_stage_metrics: list[dict[str, object]] = []
    abort_reason: str | None = None

    async def _run_one(sample: BenchmarkSample) -> tuple[dict[str, object] | None, dict[str, object] | None]:
        async with semaphore:
            try:
                return await _run_benchmark_sample(
                    sample=sample,
                    service_factory=service_factory,
                    provider_names_for_sample=provider_names_for_sample,
                    provider_metadata=provider_metadata,
                    image_bytes_cache=image_bytes_cache,
                )
            except Exception as error:
                return None, {
                    "failureType": "task_error",
                    "sampleId": sample.sample_id,
                    "taskStatus": None,
                    "error": {
                        "code": "EVAL_RUNTIME_EXCEPTION",
                        "message": str(error),
                        "retryable": False,
                    },
                    "stageBreakdownMs": [],
                    "tokenUsage": {},
                }

    first_batch_size = min(3, len(samples))
    sample_outcomes = list(await asyncio.gather(*[_run_one(sample) for sample in samples[:first_batch_size]]))
    failure_fingerprints = [
        _non_retryable_system_failure_fingerprint(failure)
        for _result, failure in sample_outcomes
    ]
    if (
        first_batch_size == 3
        and failure_fingerprints[0] is not None
        and len(set(failure_fingerprints)) == 1
    ):
        abort_reason = f"首批 3 条出现相同非重试系统错误: {failure_fingerprints[0]}"
    else:
        sample_outcomes.extend(
            await asyncio.gather(*[_run_one(sample) for sample in samples[first_batch_size:]])
        )
    for result, failure in sample_outcomes:
        if failure is not None:
            failures.append(failure)
            for stage in failure.get("stageBreakdownMs") or []:
                if stage.get("promptTokens") is not None or stage.get("completionTokens") is not None:
                    all_stage_metrics.append(
                        {
                            "stage_name": stage.get("stageName"),
                            "prompt_tokens": stage.get("promptTokens"),
                            "completion_tokens": stage.get("completionTokens"),
                        }
                    )
        if result is None:
            continue
        results.append(result)
        for stage in result.get("stageBreakdownMs") or []:
            if stage.get("promptTokens") is not None or stage.get("completionTokens") is not None:
                all_stage_metrics.append(
                    {
                        "stage_name": stage.get("stageName"),
                        "prompt_tokens": stage.get("promptTokens"),
                        "completion_tokens": stage.get("completionTokens"),
                    }
                )

    total_wall_ms = (perf_counter() - benchmark_started) * 1000
    aggregate_stage_ms: dict[str, float] = defaultdict(float)
    aggregate_token_usage = {"promptTokens": 0, "completionTokens": 0, "totalTokens": 0}
    for item in results:
        token_usage = item.get("tokenUsage") or {}
        aggregate_token_usage["promptTokens"] += int(token_usage.get("promptTokens") or 0)
        aggregate_token_usage["completionTokens"] += int(token_usage.get("completionTokens") or 0)
        aggregate_token_usage["totalTokens"] += int(token_usage.get("totalTokens") or 0)
        for stage in item.get("stageBreakdownMs") or []:
            aggregate_stage_ms[str(stage["stageName"])] += float(stage["durationMs"])

    total = len(results)
    attempted_count = len(sample_outcomes)
    aborted_count = len(samples) - attempted_count
    task_failure_count = sum(1 for failure in failures if failure.get("failureType") == "task_error")
    recognition_failure_count = sum(1 for failure in failures if failure.get("failureType") == "recognition_mismatch")
    referee_invoked_count = sum(1 for item in results if item.get("refereeInvoked"))
    langsmith_project = os.getenv("LANGSMITH_PROJECT")
    tokens_by_stage = _summarize_tokens_by_stage(all_stage_metrics)
    confusion_tags = sorted({tag for sample in samples for tag in sample.tags if tag.startswith("confusion_")})
    sample_count_for_tokens = len(results) + sum(
        1 for failure in failures if failure.get("tokenUsage")
    )
    summary = {
        "schemaVersion": "2.0",
        "manifestSampleCount": len(samples),
        "attemptedCount": attempted_count,
        "successCount": total,
        "abortedCount": aborted_count,
        "abortReason": abort_reason,
        "sampleCount": total,
        "taskFailureCount": task_failure_count,
        "recognitionFailureCount": recognition_failure_count,
        "refereeInvokedCount": referee_invoked_count,
        "benchmarkConcurrency": max(1, resolved_concurrency),
        "totalWallMs": round(total_wall_ms, 3),
        "avgSampleMs": round(total_wall_ms / len(samples), 3) if samples else 0.0,
        "aggregateStageMs": {
            stage_name: round(duration_ms, 3)
            for stage_name, duration_ms in sorted(aggregate_stage_ms.items(), key=lambda item: item[1], reverse=True)
        },
        "aggregateTokenUsage": aggregate_token_usage,
        "tokensByStage": tokens_by_stage,
        "tokensPerSampleAvg": round(
            aggregate_token_usage["totalTokens"] / sample_count_for_tokens,
            1,
        )
        if sample_count_for_tokens
        else 0.0,
        "cacheHitRate": api_cache_stats.snapshot(),
        "ambiguityTriggerRate": sum(1 for item in results if item.get("ambiguityTriggered")) / total if total else 0.0,
        "ambiguityResolvedRate": (
            sum(1 for item in results if item.get("ambiguityResolved"))
            / max(1, sum(1 for item in results if item.get("ambiguityTriggered")))
        )
        if total
        else 0.0,
        "pixelRefineWallMs": round(sum(float(item.get("pixelRefineWallMs") or 0.0) for item in results), 3),
        "pixelRefineTokenUsage": {
            "promptTokens": sum(int(item.get("pixelRefineTokenUsage", {}).get("promptTokens") or 0) for item in results),
            "completionTokens": sum(
                int(item.get("pixelRefineTokenUsage", {}).get("completionTokens") or 0) for item in results
            ),
            "totalTokens": sum(int(item.get("pixelRefineTokenUsage", {}).get("totalTokens") or 0) for item in results),
        },
        "verbatim_recognition_accuracy": sum(1 for item in results if item["recognizedOk"]) / total if total else 0.0,
        "verification_decision_accuracy": sum(1 for item in results if item["statusOk"]) / total if total else 0.0,
        "diff_span_accuracy": sum(1 for item in results if item["diffsOk"]) / total if total else 0.0,
        "diff_spans_location_accuracy": sum(1 for item in results if item["diffSpansOk"]) / total if total else 0.0,
        "bbox_presence_rate": sum(1 for item in results if item["bboxOk"]) / total if total else 0.0,
        "review_rate": sum(1 for sample in samples if sample.expected_status == VerificationStatus.REVIEW) / len(samples)
        if samples
        else 0.0,
        "per_tag_pass_rate": {
            tag: _compute_tag_pass_rate(results, tag)
            for tag in sorted({tag for sample in samples for tag in sample.tags})
        },
        "perConfusionPairAccuracy": {
            tag: _compute_tag_pass_rate(results, tag)
            for tag in confusion_tags
        },
        "promptManifestDigests": sorted({item["promptManifestDigest"] for item in results}),
        "providers": sorted({provider for item in results for provider in item["providerNames"]}),
        "models": sorted({item["model"] for item in results}),
        "baseUrls": sorted({item["baseUrl"] for item in results}),
        "langsmithProject": langsmith_project,
        "langsmithProjectUrl": f"https://smith.langchain.com/o/default/projects/p/{langsmith_project}" if langsmith_project else None,
        "langsmithTracingEnabled": os.getenv("LANGSMITH_TRACING", "").strip().lower() in {"1", "true", "yes", "on"},
    }
    return summary, results, failures


def _non_retryable_system_failure_fingerprint(failure: dict[str, object] | None) -> str | None:
    if not failure or failure.get("failureType") != "task_error":
        return None
    error = failure.get("error")
    if not isinstance(error, dict) or error.get("retryable") is not False:
        return None
    code = str(error.get("code") or "unknown")
    message = str(error.get("message") or "unknown")
    normalized_message = _REQUEST_ID_PATTERN.sub(r"\1<request-id>", message)
    return f"{code}: {normalized_message}"
