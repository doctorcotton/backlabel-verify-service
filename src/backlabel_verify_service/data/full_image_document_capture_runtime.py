from __future__ import annotations

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    DocumentCapturePlan,
    DocumentFieldCaptureBundle,
    PlannedFieldCapture,
    PreparedFieldCapture,
    RegionCandidate,
)
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.application.models import LosslessCropResult


class FullImageDocumentCaptureRuntime:
    """离线评测的确定性兜底，避免测试 stub 触发真实定位模型。"""

    provider_name = "full-image-document-capture"

    async def prepare_document(
        self,
        *,
        field_plans: list[AgentFieldPlan],
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> DocumentFieldCaptureBundle:
        del trace_id, debug
        prepared_fields: list[PreparedFieldCapture] = []
        for field_plan in field_plans:
            candidate = RegionCandidate(
                candidate_id=f"{field_plan.field_key}-full-image",
                bounding_box=BoundingBox(left=0.0, top=0.0, width=1.0, height=1.0),
                score=1.0,
                rationale="offline_full_image_fallback",
            )
            crop = LosslessCropResult(
                candidate_id=candidate.candidate_id,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                width=1,
                height=1,
                bounding_box=candidate.bounding_box,
            )
            prepared_fields.append(
                PreparedFieldCapture(
                    field_plan=field_plan,
                    candidate_attempts=[[candidate]],
                    planned_captures=[PlannedFieldCapture(candidate=candidate, crop=crop)],
                )
            )
        return DocumentFieldCaptureBundle(
            plan=DocumentCapturePlan(fields=[]),
            prepared_fields=prepared_fields,
            stage_metric_payloads=[],
        )
