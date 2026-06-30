from __future__ import annotations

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
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedFieldInput


class StubFieldWorkflowRuntime:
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
            candidate_id="cand-1",
            bounding_box=BoundingBox(left=10, top=20, width=120, height=24),
            score=0.96,
            rationale="字段正文区域",
        )
        crop = LosslessCropResult(
            candidate_id="cand-1",
            image_bytes=b"crop-bytes",
            image_mime_type="image/png",
            width=120,
            height=24,
            bounding_box=candidate.bounding_box,
        )
        provider_result = ProviderRegionOcrResult(
            provider_name="vllm_a",
            text="COOL",
            confidence=0.93,
            rationale="像素裁决后修正",
            normalized_text="cool",
            raw_text="C00L",
            audit_flags=[{"charIndex": 1, "group": "0O"}],
            pixel_refine_events=[{"action": "corrected", "resolvedChar": "O"}],
        )
        return FieldAgentExecution(
            field_plan=field_plan,
            candidate_attempts=[[candidate]],
            candidate_matrices=[CandidateOcrMatrix(candidate=candidate, crop=crop, provider_results=[provider_result])],
            decision=FieldDecisionOutcome(
                field_key=field_plan.field_key,
                recognized_text="COOL",
                confidence=0.93,
                decision_reason="pixel_audit_corrected:1:0.93",
                selected_candidate_id="cand-1",
                selected_provider_name="vllm_a",
                bounding_box=candidate.bounding_box,
                provider_results=[provider_result],
                raw_recognized_text="C00L",
                audit_applied=True,
            ),
            manager_notes="field-finished",
        )


async def test_agent_field_verification_task_exposes_audit_artifacts() -> None:
    runtime = StubFieldWorkflowRuntime()
    service = VerificationApplicationService.build_agent_field_eval(field_workflow_runtime=runtime)

    task = await service.submit_agent_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="serial_code",
                expected_text="COOL",
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="agent-doc",
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    provider_matrix = next(
        artifact
        for artifact in finished_task.artifacts
        if artifact.stage_name == "field_provider_matrix"
    )
    field_referee = next(
        artifact
        for artifact in finished_task.artifacts
        if artifact.stage_name == "field_referee_decision"
    )

    assert provider_matrix.summary["providerAudit"][0]["rawText"] == "C00L"
    assert provider_matrix.summary["providerAudit"][0]["auditedText"] == "COOL"
    assert provider_matrix.summary["providerAudit"][0]["auditTriggered"] is True
    assert field_referee.summary["auditApplied"] is True
    assert field_referee.summary["rawRecognizedText"] == "C00L"
