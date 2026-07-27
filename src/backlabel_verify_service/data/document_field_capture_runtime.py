from __future__ import annotations

import io
from time import perf_counter

from PIL import Image, ImageDraw

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    DocumentFieldCaptureBundle,
    PlannedFieldCapture,
    PreparedFieldCapture,
    RegionCandidate,
    StageMetricRecord,
)
from backlabel_verify_service.application.ports import (
    DocumentRegionPlanner,
    LosslessRegionCropper,
    PromptRegistry,
)
from backlabel_verify_service.data.agent_env_config import (
    agent_max_locate_candidates,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
)
from backlabel_verify_service.data.lossless_region_cropper import (
    resolve_bounding_box_to_pixels,
)
from backlabel_verify_service.data.openai_agent_tools import (
    _LONG_TEXT_FIELD_KEYS,
)
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)

# 兼容一个发布周期，外部测试和扩展应改用 AgentModelSettings。
_AgentModelConfig = AgentModelSettings
class OpenAiDocumentFieldCaptureRuntime:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        document_region_planner: DocumentRegionPlanner,
        lossless_region_cropper: LosslessRegionCropper,
    ) -> None:
        self._prompt_registry = prompt_registry
        self._document_region_planner = document_region_planner
        self._lossless_region_cropper = lossless_region_cropper

    @traceable_stage("document_field_capture", run_type="chain")
    async def prepare_document(
        self,
        *,
        field_plans: list[AgentFieldPlan],
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> DocumentFieldCaptureBundle:
        del debug
        bind_run_metadata(
            trace_id=trace_id,
            field_keys=[plan.field_key for plan in field_plans],
            image_mime_type=image_mime_type,
        )
        if not field_plans:
            return DocumentFieldCaptureBundle(plan=self._empty_plan(), prepared_fields=[])

        max_candidates = agent_max_locate_candidates()
        started_at = perf_counter()
        plan = await self._document_region_planner.plan(
            field_plans=field_plans,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            max_candidates=max_candidates,
        )
        stage_metrics = [
            StageMetricRecord(
                stage_name="document_field_capture_plan",
                provider_name=self._document_region_planner.provider_name,
                status="succeeded",
                duration_ms=(perf_counter() - started_at) * 1000,
            )
        ]
        source_image = Image.open(io.BytesIO(image_bytes))
        image_width, image_height = source_image.size

        prepared_fields: list[PreparedFieldCapture] = []
        capture_sheet_items: list[tuple[str, RegionCandidate]] = []
        for field_plan in field_plans:
            plan_field = next((item for item in plan.fields if item.field_key == field_plan.field_key), None)
            candidates = plan_field.candidates if plan_field is not None else []
            deduped_candidates = self._dedupe_candidates(field_plan=field_plan, candidates=candidates)
            planned_captures: list[PlannedFieldCapture] = []
            for candidate in deduped_candidates:
                crop_started_at = perf_counter()
                padded_candidate = self._expand_candidate(
                    field_plan=field_plan,
                    candidate=candidate,
                    image_width=image_width,
                    image_height=image_height,
                )
                try:
                    crop = await self._lossless_region_cropper.crop(
                        image_bytes=image_bytes,
                        image_mime_type=image_mime_type,
                        candidate=padded_candidate,
                    )
                    planned_captures.append(PlannedFieldCapture(candidate=padded_candidate, crop=crop))
                    capture_sheet_items.append((field_plan.field_key, padded_candidate))
                    stage_metrics.append(
                        StageMetricRecord(
                            stage_name="field_region_crop",
                            provider_name=self._lossless_region_cropper.provider_name,
                            status="succeeded",
                            duration_ms=(perf_counter() - crop_started_at) * 1000,
                            block_id=field_plan.field_key,
                        )
                    )
                except Exception as error:
                    planned_captures.append(
                        PlannedFieldCapture(candidate=padded_candidate, crop=None, crop_error=str(error))
                    )
                    stage_metrics.append(
                        StageMetricRecord(
                            stage_name="field_region_crop",
                            provider_name=self._lossless_region_cropper.provider_name,
                            status="failed",
                            duration_ms=(perf_counter() - crop_started_at) * 1000,
                            block_id=field_plan.field_key,
                        )
                    )
            prepared_fields.append(
                PreparedFieldCapture(
                    field_plan=field_plan,
                    candidate_attempts=[deduped_candidates] if deduped_candidates else [[]],
                    planned_captures=planned_captures,
                )
            )
        return DocumentFieldCaptureBundle(
            plan=plan,
            prepared_fields=prepared_fields,
            stage_metrics=stage_metrics,
            capture_sheet_png=self._build_capture_sheet(
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                capture_sheet_items=capture_sheet_items,
            ),
        )

    def _empty_plan(self):
        from backlabel_verify_service.application.models import DocumentCapturePlan

        return DocumentCapturePlan(fields=[])

    def _expand_candidate(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidate: RegionCandidate,
        image_width: int,
        image_height: int,
    ) -> RegionCandidate:
        bbox = resolve_bounding_box_to_pixels(
            candidate.bounding_box,
            image_width=image_width,
            image_height=image_height,
        )
        if field_plan.field_key in _LONG_TEXT_FIELD_KEYS:
            ratio = 0.04
            min_padding = 16.0
            max_padding = 48.0
        else:
            ratio = 0.02
            min_padding = 8.0
            max_padding = 24.0
        horizontal_padding = min(max(bbox.width * ratio, min_padding), max_padding)
        vertical_padding = min(max(bbox.height * ratio, min_padding), max_padding)
        return RegionCandidate(
            candidate_id=candidate.candidate_id,
            bounding_box=BoundingBox(
                left=max(0.0, bbox.left - horizontal_padding),
                top=max(0.0, bbox.top - vertical_padding),
                width=bbox.width + horizontal_padding * 2,
                height=bbox.height + vertical_padding * 2,
            ),
            score=candidate.score,
            rationale=candidate.rationale,
        )

    def _dedupe_candidates(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidates: list[RegionCandidate],
    ) -> list[RegionCandidate]:
        del field_plan
        ranked = sorted(candidates, key=lambda item: item.score, reverse=True)
        accepted: list[RegionCandidate] = []
        for candidate in ranked:
            if candidate.bounding_box.width <= 0 or candidate.bounding_box.height <= 0:
                continue
            if any(self._iou(candidate.bounding_box, kept.bounding_box) >= 0.85 for kept in accepted):
                continue
            accepted.append(candidate)
        return accepted

    def _iou(self, left_box: BoundingBox, right_box: BoundingBox) -> float:
        left = max(left_box.left, right_box.left)
        top = max(left_box.top, right_box.top)
        right = min(left_box.left + left_box.width, right_box.left + right_box.width)
        bottom = min(left_box.top + left_box.height, right_box.top + right_box.height)
        if right <= left or bottom <= top:
            return 0.0
        intersection = (right - left) * (bottom - top)
        union = left_box.width * left_box.height + right_box.width * right_box.height - intersection
        if union <= 0:
            return 0.0
        return intersection / union

    def _build_capture_sheet(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        capture_sheet_items: list[tuple[str, RegionCandidate]],
    ) -> bytes | None:
        del image_mime_type
        if not capture_sheet_items:
            return None
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        drawer = ImageDraw.Draw(image)
        for field_key, candidate in capture_sheet_items:
            bbox = candidate.bounding_box
            left = int(bbox.left)
            top = int(bbox.top)
            right = int(bbox.left + bbox.width)
            bottom = int(bbox.top + bbox.height)
            drawer.rectangle((left, top, right, bottom), outline=(255, 0, 0), width=3)
            drawer.text((left, max(0, top - 14)), f"{field_key}/{candidate.candidate_id}", fill=(255, 0, 0))
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()
