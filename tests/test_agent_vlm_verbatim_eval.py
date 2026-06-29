from __future__ import annotations

import json
from pathlib import Path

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
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, VerificationStatus
from backlabel_verify_service.eval.agent_vlm_verbatim_benchmark import (
    BenchmarkSample,
    load_benchmark_manifest,
    run_prompt_benchmark,
)

FIXTURE_MANIFEST_PATH = Path("tests/fixtures/agent_vlm_verbatim/manifest.json")


class StubFieldWorkflowRuntime:
    # 测试集用 stub runtime 回放识别结果，验证核对内核与指标聚合，不依赖真实 VLM。
    provider_metadata = {
        "model": "stub-agent-vlm-verbatim-v1",
        "baseUrl": "stub://agent-vlm-verbatim",
    }

    def __init__(self, sample: BenchmarkSample) -> None:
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
            image_bytes=b"fixture-crop",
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
            manager_notes="fixture-eval",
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


async def test_agent_vlm_verbatim_fixture_eval_generates_stable_metrics() -> None:
    samples = load_benchmark_manifest(FIXTURE_MANIFEST_PATH)

    def service_factory(sample: BenchmarkSample) -> VerificationApplicationService:
        return VerificationApplicationService.build_agent_field_eval(
            field_workflow_runtime=StubFieldWorkflowRuntime(sample)
        )

    def provider_names(sample: BenchmarkSample) -> list[str]:
        return [result.provider_name for result in StubFieldWorkflowRuntime(sample)._build_provider_results()]

    summary, _results, failures = await run_prompt_benchmark(
        samples=samples,
        service_factory=service_factory,
        provider_metadata=StubFieldWorkflowRuntime.provider_metadata,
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
