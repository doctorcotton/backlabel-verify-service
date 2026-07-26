from __future__ import annotations

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    DocumentCapturePlan,
    DocumentCapturePlanField,
    DocumentFieldCaptureBundle,
    FieldAgentExecution,
    FieldDecisionOutcome,
    LosslessCropResult,
    PlannedFieldCapture,
    PreparedFieldCapture,
    ProviderRegionOcrResult,
    RegionCandidate,
    StageMetricRecord,
)
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedFieldInput,
)


class StubDocumentFieldCaptureRuntime:
    async def prepare_document(
        self,
        *,
        field_plans: list[AgentFieldPlan],
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> DocumentFieldCaptureBundle:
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
        field_plan = field_plans[0]
        return DocumentFieldCaptureBundle(
            plan=DocumentCapturePlan(fields=[DocumentCapturePlanField(field_key=field_plan.field_key, candidates=[candidate])]),
            prepared_fields=[
                PreparedFieldCapture(
                    field_plan=field_plan,
                    candidate_attempts=[[candidate]],
                    planned_captures=[PlannedFieldCapture(candidate=candidate, crop=crop)],
                )
            ],
            stage_metrics=[
                StageMetricRecord("document_field_capture_plan", "document-field-capture-planner", "succeeded", 1.0)
            ],
            capture_sheet_png=b"sheet-bytes",
        )


class StubFieldWorkflowRuntime:
    async def run_field(
        self,
        *,
        field_capture: PreparedFieldCapture,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        del trace_id, debug
        candidate = field_capture.planned_captures[0].candidate
        crop = field_capture.planned_captures[0].crop
        assert crop is not None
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
            field_plan=field_capture.field_plan,
            candidate_attempts=field_capture.candidate_attempts,
            candidate_matrices=[CandidateOcrMatrix(candidate=candidate, crop=crop, provider_results=[provider_result])],
            decision=FieldDecisionOutcome(
                field_key=field_capture.field_plan.field_key,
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
    service = VerificationApplicationService.build_agent_field_eval(
        document_field_capture_runtime=StubDocumentFieldCaptureRuntime(),
        field_workflow_runtime=runtime,
    )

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
    capture_plan = next(
        artifact
        for artifact in finished_task.artifacts
        if artifact.stage_name == "document_field_capture_plan"
    )
    field_referee = next(
        artifact
        for artifact in finished_task.artifacts
        if artifact.stage_name == "field_referee_decision"
    )

    assert capture_plan.summary["fieldCount"] == 1
    assert provider_matrix.summary["providerAudit"][0]["rawText"] == "C00L"
    assert provider_matrix.summary["providerAudit"][0]["auditedText"] == "COOL"
    assert provider_matrix.summary["providerAudit"][0]["confidence"] == 0.93
    assert provider_matrix.summary["providerAudit"][0]["rationale"] == "像素裁决后修正"
    assert provider_matrix.summary["providerAudit"][0]["errorMessage"] is None
    assert provider_matrix.summary["providerAudit"][0]["auditTriggered"] is True
    assert field_referee.summary["auditApplied"] is True
    assert field_referee.summary["rawRecognizedText"] == "C00L"
    assert field_referee.summary["recognizedText"] == "COOL"
    assert field_referee.summary["decisionReason"] == "pixel_audit_corrected:1:0.93"
