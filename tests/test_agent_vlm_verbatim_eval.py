from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pytest

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    FieldAgentExecution,
    FieldDecisionOutcome,
    LosslessCropResult,
    ProviderRegionOcrResult,
    RegionCandidate,
)
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedFieldInput, VerificationStatus
from backlabel_verify_service.domain.verification import build_character_diffs

DATASET_PATH = Path("tests/datasets/agent_vlm_verbatim/manifest.json")


@dataclass(slots=True, frozen=True)
class DatasetSample:
    sample_id: str
    image_path: Path
    field_key: str
    golden_visible_text: str
    expected_text: str
    comparison_rule: ComparisonRule
    expected_status: VerificationStatus
    golden_bounding_box: BoundingBox
    tags: tuple[str, ...]


class DatasetFieldWorkflowRuntime:
    # 评测 harness 用 stub runtime 固定回放识别结果，便于稳定验证 dataset schema、聚合指标和结果结构。
    provider_metadata = {
        "model": "stub-agent-vlm-verbatim-v1",
        "baseUrl": "stub://agent-vlm-verbatim",
    }

    def __init__(self, sample: DatasetSample) -> None:
        self._sample = sample

    async def run_field(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        del image_bytes, image_mime_type, trace_id, debug
        candidate = RegionCandidate(
            candidate_id=f"{self._sample.sample_id}-candidate-1",
            bounding_box=self._sample.golden_bounding_box,
            score=0.95,
            rationale="字段正文区域最完整",
        )
        crop = LosslessCropResult(
            candidate_id=candidate.candidate_id,
            image_bytes=b"dataset-crop",
            image_mime_type="image/png",
            width=int(self._sample.golden_bounding_box.width),
            height=int(self._sample.golden_bounding_box.height),
            bounding_box=candidate.bounding_box,
        )
        provider_results = self._build_provider_results()
        return FieldAgentExecution(
            field_plan=field_plan,
            candidate_attempts=[[candidate]],
            candidate_matrices=[CandidateOcrMatrix(candidate=candidate, crop=crop, provider_results=provider_results)],
            decision=FieldDecisionOutcome(
                field_key=field_plan.field_key,
                recognized_text=self._sample.golden_visible_text,
                confidence=0.45 if self._sample.expected_status == VerificationStatus.REVIEW else 0.96,
                decision_reason=(
                    "referee:provider_disagreement_kept_visible_text"
                    if "multi_provider_disagreement" in self._sample.tags
                    else "provider_consensus_selected:2:0.96"
                ),
                selected_candidate_id=candidate.candidate_id,
                selected_provider_name="vllm_b" if "multi_provider_disagreement" in self._sample.tags else "vllm_a",
                bounding_box=candidate.bounding_box,
                disagreeing_providers=["vllm_a"] if "multi_provider_disagreement" in self._sample.tags else [],
                provider_results=provider_results,
            ),
            manager_notes="dataset-eval",
            stage_metric_payloads=[
                {
                    "stage_name": "field_region_candidates",
                    "provider_name": "field-locator-tool",
                    "status": "succeeded",
                    "duration_ms": 1.0,
                    "block_id": field_plan.field_key,
                    "round_index": 1,
                },
                {
                    "stage_name": "field_provider_matrix",
                    "provider_name": "vllm_a",
                    "status": "succeeded",
                    "duration_ms": 2.0,
                    "block_id": field_plan.field_key,
                    "round_index": None,
                },
            ],
        )

    def _build_provider_results(self) -> list[ProviderRegionOcrResult]:
        primary = ProviderRegionOcrResult(
            provider_name="vllm_a",
            text=self._sample.golden_visible_text,
            confidence=0.45 if self._sample.expected_status == VerificationStatus.REVIEW else 0.96,
            rationale="主识别结果",
            normalized_text=self._sample.golden_visible_text,
        )
        if "multi_provider_disagreement" not in self._sample.tags:
            secondary_text = self._sample.golden_visible_text
        else:
            secondary_text = self._sample.expected_text
        secondary = ProviderRegionOcrResult(
            provider_name="vllm_b",
            text=secondary_text,
            confidence=0.94,
            rationale="复核结果",
            normalized_text=secondary_text,
        )
        return [primary, secondary]


def _load_dataset() -> list[DatasetSample]:
    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return [
        DatasetSample(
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


def _resolve_content_type(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    if suffix == ".svg":
        return "image/svg+xml"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    return "image/png"


async def _run_dataset_eval(
    *,
    samples: list[DatasetSample],
    service_factory,
    provider_metadata: dict[str, str],
    provider_names_for_sample,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    failures: list[dict[str, object]] = []
    results: list[dict[str, object]] = []

    for sample in samples:
        service = service_factory(sample)
        start = perf_counter()
        task = await service.submit_agent_verification_task(
            filename=sample.image_path.name,
            file_bytes=sample.image_path.read_bytes(),
            content_type=_resolve_content_type(sample.image_path),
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

        assert finished_task is not None
        assert finished_task.verification is not None
        assert finished_task.artifacts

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
        if not sample_ok:
            failures.append(
                {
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
            )

        results.append(
            {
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
            }
        )

    total = len(results)
    summary = {
        "sampleCount": total,
        "verbatim_recognition_accuracy": sum(1 for item in results if item["recognizedOk"]) / total,
        "verification_decision_accuracy": sum(1 for item in results if item["statusOk"]) / total,
        "diff_span_accuracy": sum(1 for item in results if item["diffsOk"]) / total,
        "diff_spans_location_accuracy": sum(1 for item in results if item["diffSpansOk"]) / total,
        "bbox_presence_rate": sum(1 for item in results if item["bboxOk"]) / total,
        "review_rate": sum(1 for sample in samples if sample.expected_status == VerificationStatus.REVIEW) / total,
        "per_tag_pass_rate": {
            tag: (
                sum(
                    1
                    for item in results
                    if tag in item["tags"]
                    and all([item["recognizedOk"], item["statusOk"], item["diffsOk"], item["diffSpansOk"], item["bboxOk"]])
                )
                / sum(1 for item in results if tag in item["tags"])
            )
            for tag in sorted({tag for sample in samples for tag in sample.tags})
        },
        "promptManifestDigests": sorted({item["promptManifestDigest"] for item in results}),
        "providers": sorted({provider for item in results for provider in item["providerNames"]}),
        "models": sorted({item["model"] for item in results}),
        "baseUrls": sorted({item["baseUrl"] for item in results}),
    }
    return summary, failures


async def test_agent_vlm_verbatim_stub_eval_generates_stable_metrics() -> None:
    samples = _load_dataset()

    def service_factory(sample: DatasetSample) -> VerificationApplicationService:
        return VerificationApplicationService.build_default(field_workflow_runtime=DatasetFieldWorkflowRuntime(sample))

    def provider_names(sample: DatasetSample) -> list[str]:
        return [result.provider_name for result in DatasetFieldWorkflowRuntime(sample)._build_provider_results()]

    summary, failures = await _run_dataset_eval(
        samples=samples,
        service_factory=service_factory,
        provider_metadata=DatasetFieldWorkflowRuntime.provider_metadata,
        provider_names_for_sample=provider_names,
    )

    print(json.dumps({"summary": summary, "failures": failures}, ensure_ascii=False, indent=2))

    assert summary["verbatim_recognition_accuracy"] == 1.0
    assert summary["verification_decision_accuracy"] == 1.0
    assert summary["diff_span_accuracy"] == 1.0
    assert summary["diff_spans_location_accuracy"] == 1.0
    assert summary["bbox_presence_rate"] == 1.0
    assert summary["review_rate"] > 0.0
    assert summary["per_tag_pass_rate"]["typo"] == 1.0
    assert summary["per_tag_pass_rate"]["review"] == 1.0
    assert not failures


if os.getenv("RUN_LIVE_VLM") != "1":
    _LIVE_VLM_SKIP_REASON = "未设置 RUN_LIVE_VLM=1，跳过 agent_vlm_only 真实 VLM 评测"
elif not (os.getenv("AGENT_MANAGER_API_KEY") or os.getenv("OPENAI_API_KEY")):
    _LIVE_VLM_SKIP_REASON = "未设置 AGENT_MANAGER_API_KEY 或 OPENAI_API_KEY，跳过真实 VLM 评测"
else:
    _LIVE_VLM_SKIP_REASON = None


@pytest.mark.live_vlm
async def test_agent_vlm_verbatim_live_eval_reports_metrics() -> None:
    if _LIVE_VLM_SKIP_REASON is not None:
        pytest.skip(_LIVE_VLM_SKIP_REASON)

    samples = _load_dataset()

    def service_factory(_sample: DatasetSample) -> VerificationApplicationService:
        return VerificationApplicationService.build_default()

    summary, failures = await _run_dataset_eval(
        samples=samples,
        service_factory=service_factory,
        provider_metadata={
            "model": os.getenv("AGENT_MANAGER_MODEL") or os.getenv("OPENAI_MODEL") or "unknown",
            "baseUrl": os.getenv("AGENT_MANAGER_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "unknown",
        },
        provider_names_for_sample=lambda _sample: [],
    )

    print(json.dumps({"summary": summary, "failures": failures}, ensure_ascii=False, indent=2))

    assert summary["sampleCount"] == len(samples)
    assert summary["promptManifestDigests"]
