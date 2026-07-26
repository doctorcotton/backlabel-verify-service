from __future__ import annotations

from backlabel_verify_service.application.models import (
    TaskKind,
    TaskStatus,
    VerificationTask,
)
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    BoundingBox,
    FieldVerificationResult,
    PipelineProfile,
    VerificationResult,
    VerificationStatus,
    VerificationSummary,
    VisualEvidenceLevel,
    VisualEvidenceStatus,
    VisualFieldEvidence,
    VisualVerificationResult,
)
from backlabel_verify_service.presentation.api import serialize_task


def test_task_payload_exposes_semantic_visual_comparison_and_overlay() -> None:
    task = VerificationTask(
        task_id="task_visual",
        trace_id="trace_visual",
        document_id="doc_visual",
        pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        filename="label.png",
        content_type="image/png",
        template_id=None,
        debug=False,
        status=TaskStatus.SUCCEEDED,
        task_kind=TaskKind.VERIFICATION,
    )
    task.verification = VerificationResult(
        status=VerificationStatus.REVIEW,
        summary=VerificationSummary(checked_field_count=1, pass_count=0, fail_count=0, review_count=1),
        items=[
            FieldVerificationResult(
                field_key="product_code",
                expected_text="A0B1",
                actual_text="AOB1",
                recognized_text="AOB1",
                status=VerificationStatus.REVIEW,
                matched_rule="verbatim_match",
                decision_reason="manual_gate_required",
            )
        ],
        visual_evidence=VisualVerificationResult(
            evidence_level=VisualEvidenceLevel.PROFILE_ASSISTED,
            fields=[
                VisualFieldEvidence(
                    field_key="product_code",
                    status=VisualEvidenceStatus.MISMATCH_EVIDENCE,
                    evidence_level=VisualEvidenceLevel.PROFILE_ASSISTED,
                    decision_reason="profile_assisted_visible_text_mismatch",
                    bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
                )
            ],
        ),
    )
    task.artifacts = [
        ArtifactReference(
            artifact_id="artifact_overlay",
            stage_name="verification_overlay_image",
            provider_name="outline-structure-visual-evidence",
            content_type="image/png",
            storage_uri="memory://artifacts/task_visual/artifact_overlay",
        )
    ]

    payload = serialize_task(task)

    visual = payload["verification"]["visualComparison"]
    assert payload["verification"]["evidenceLevel"] == "PROFILE_ASSISTED"
    assert payload["verification"]["semanticComparison"]["fields"][0]["actualText"] == "AOB1"
    assert visual["fields"][0]["status"] == "MISMATCH_EVIDENCE"
    assert payload["verification"]["overlay"]["storageUri"].endswith("artifact_overlay")
