from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedFieldInput, VerificationStatus
from backlabel_verify_service.domain.verification import build_character_diffs
from backlabel_verify_service.observability.langsmith_tracing import bind_run_metadata, traceable_stage

DEFAULT_EVAL_MANIFEST_PATH = Path("eval/agent_vlm_verbatim/manifest.json")
MIN_LIVE_IMAGE_DIMENSION = 32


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
) -> tuple[dict[str, object] | None, dict[str, object] | None]:
    bind_run_metadata(
        sampleId=sample.sample_id,
        fieldKey=sample.field_key,
        imagePath=str(sample.image_path),
        providers=provider_names_for_sample(sample) if callable(provider_names_for_sample) else [],
    )
    service = service_factory(sample)
    start = perf_counter()
    task = await service.submit_agent_verification_task(
        filename=sample.image_path.name,
        file_bytes=sample.image_path.read_bytes(),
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

    if finished_task is None or finished_task.verification is None or not finished_task.artifacts:
        return None, {
            "failureType": "task_error",
            "sampleId": sample.sample_id,
            "taskStatus": None if finished_task is None else finished_task.status.value,
            "error": None if finished_task is None else _serialize_verification_error(finished_task.error),
        }

    referee_invoked = any(
        artifact.stage_name == "field_referee_decision" for artifact in finished_task.artifacts
    )
    item = finished_task.verification.items[0]
    prompt_manifest_summary = next(
        artifact.summary
        for artifact in finished_task.artifacts
        if artifact.stage_name == "agent_prompt_manifest"
    )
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
    }
    return result, failure


async def run_prompt_benchmark(
    *,
    samples: list[BenchmarkSample],
    service_factory,
    provider_metadata: dict[str, str],
    provider_names_for_sample,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    failures: list[dict[str, object]] = []
    results: list[dict[str, object]] = []

    for sample in samples:
        result, failure = await _run_benchmark_sample(
            sample=sample,
            service_factory=service_factory,
            provider_names_for_sample=provider_names_for_sample,
            provider_metadata=provider_metadata,
        )
        if failure is not None:
            failures.append(failure)
        if result is None:
            continue
        results.append(result)

    total = len(results)
    task_failure_count = sum(1 for failure in failures if failure.get("failureType") == "task_error")
    recognition_failure_count = sum(1 for failure in failures if failure.get("failureType") == "recognition_mismatch")
    referee_invoked_count = sum(1 for item in results if item.get("refereeInvoked"))
    summary = {
        "sampleCount": total,
        "taskFailureCount": task_failure_count,
        "recognitionFailureCount": recognition_failure_count,
        "refereeInvokedCount": referee_invoked_count,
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
        "promptManifestDigests": sorted({item["promptManifestDigest"] for item in results}),
        "providers": sorted({provider for item in results for provider in item["providerNames"]}),
        "models": sorted({item["model"] for item in results}),
        "baseUrls": sorted({item["baseUrl"] for item in results}),
        "langsmithProject": os.getenv("LANGSMITH_PROJECT"),
        "langsmithTracingEnabled": os.getenv("LANGSMITH_TRACING", "").strip().lower() in {"1", "true", "yes", "on"},
    }
    return summary, failures
