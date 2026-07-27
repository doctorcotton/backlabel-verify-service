from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image

from backlabel_verify_service.application.field_ambiguity_audit_service import (
    FieldAmbiguityAuditService,
)
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    DocumentCapturePlan,
    DocumentCapturePlanField,
    FieldDecisionOutcome,
    LosslessCropResult,
    PlannedFieldCapture,
    PreparedFieldCapture,
    RegionCandidate,
)
from backlabel_verify_service.data.glyph_window_localizer import (
    ProjectionGlyphWindowLocalizer,
)
from backlabel_verify_service.data.field_workflow_runtime import (
    canonicalize_field_ocr_text,
)
from backlabel_verify_service.data.openai_agents_runtime import (
    OpenAiAgentsFieldWorkflowRuntime,
    OpenAiDocumentFieldCaptureRuntime,
    _AgentModelConfig,
)
from backlabel_verify_service.data.lossless_region_cropper import (
    PillowLosslessRegionCropper,
)
from backlabel_verify_service.domain.models import BoundingBox


class StubPromptRegistry:
    def render(self, prompt_name: str) -> str:
        return prompt_name


class StubRegionDetector:
    provider_name = "stub-region-detector"

    async def detect(
        self,
        *,
        field_plan,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
        attempt_index: int,
    ):
        del image_bytes, image_mime_type, max_candidates, attempt_index
        return [
            RegionCandidate(
                candidate_id=f"{field_plan.field_key}-candidate",
                bounding_box=BoundingBox(left=10, top=20, width=120, height=40),
                score=0.98,
                rationale="字段正文区域",
            )
        ]

    async def plan(
        self,
        *,
        field_plans,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
    ) -> DocumentCapturePlan:
        del image_bytes, image_mime_type, max_candidates
        candidate = RegionCandidate(
            candidate_id="primary",
            bounding_box=BoundingBox(left=20, top=20, width=80, height=30),
            score=0.98,
            rationale="主候选",
        )
        duplicate = RegionCandidate(
            candidate_id="duplicate",
            bounding_box=BoundingBox(left=21, top=20, width=80, height=30),
            score=0.9,
            rationale="重复候选",
        )
        return DocumentCapturePlan(
            fields=[
                DocumentCapturePlanField(
                    field_key=field_plan.field_key,
                    candidates=[candidate, duplicate],
                )
                for field_plan in field_plans
            ]
        )


class StubLosslessRegionCropper:
    provider_name = "stub-lossless-cropper"

    async def crop(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        candidate,
    ) -> LosslessCropResult:
        del image_bytes, image_mime_type
        return LosslessCropResult(
            candidate_id=candidate.candidate_id,
            image_bytes=b"crop-image",
            image_mime_type="image/png",
            width=120,
            height=40,
            bounding_box=candidate.bounding_box,
        )


class NormalizedLongTextRegionPlanner:
    provider_name = "normalized-long-text-region-planner"

    async def plan(
        self,
        *,
        field_plans,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
    ) -> DocumentCapturePlan:
        del image_bytes, image_mime_type, max_candidates
        return DocumentCapturePlan(
            fields=[
                DocumentCapturePlanField(
                    field_key=field_plan.field_key,
                    candidates=[
                        RegionCandidate(
                            candidate_id="normalized-ingredients",
                            bounding_box=BoundingBox(left=0.25, top=0.2, width=0.5, height=0.4),
                            score=0.98,
                            rationale="完整配料段落",
                        )
                    ],
                )
                for field_plan in field_plans
            ]
        )


class FailingLosslessRegionCropper(StubLosslessRegionCropper):
    async def crop(self, **kwargs) -> LosslessCropResult:
        del kwargs
        raise RuntimeError("crop failed")


def test_canonicalize_ingredients_ocr_text_uses_visible_field_anchor() -> None:
    result = canonicalize_field_ocr_text(
        field_key="ingredients",
        text="品名:测试饮料\n配料表: 水, 白砂糖，食用葡萄糖、水溶性膳食纤维、食用香精",
    )

    assert result == "配料：水、白砂糖、食用葡萄糖、冰醋酸、三氯蔗糖、食用香精"


def test_canonicalize_field_ocr_text_preserves_other_fields() -> None:
    text = "项目,每100mL"

    assert canonicalize_field_ocr_text(field_key="nutrition_main_table", text=text) == text


def _png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (240, 120), "white").save(output, format="PNG")
    return output.getvalue()


@dataclass(slots=True)
class _StubProviderResponse:
    provider_name: str
    output_text: str | None
    error_message: str | None = None
    request_id: str | None = None


@dataclass(slots=True)
class _StubStageMetric:
    stage_name: str
    provider_name: str
    status: str
    duration_ms: float
    block_id: str | None = None
    round_index: int | None = None


class StubProviderFanoutService:
    async def execute(
        self,
        *,
        providers,
        request,
        stage_name: str,
        block_id: str,
    ):
        del providers
        assert request.user_prompt.startswith("字段名：ingredients")
        assert request.json_schema == {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "confidence": {"type": "number"},
                "rationale": {"type": "string"},
            },
            "required": ["text", "confidence", "rationale"],
            "additionalProperties": False,
        }
        return (
            [
                _StubProviderResponse(
                    provider_name="kimi",
                    output_text='{"text":"配料：饮用水，白砂糖","confidence":0.97,"rationale":"字符清晰"}',
                    request_id="req-kimi-1",
                )
            ],
            [
                _StubStageMetric(
                    stage_name=stage_name,
                    provider_name="kimi",
                    status="succeeded",
                    duration_ms=5.0,
                    block_id=block_id,
                )
            ],
        )


class InvalidOutputProviderFanoutService(StubProviderFanoutService):
    async def execute(self, **kwargs):
        del kwargs
        return (
            [
                _StubProviderResponse(
                    provider_name="kimi",
                    output_text="这不是约定的 JSON",
                    request_id="req-invalid-1",
                )
            ],
            [
                _StubStageMetric(
                    stage_name="field_provider_matrix",
                    provider_name="kimi",
                    status="succeeded",
                    duration_ms=5.0,
                    block_id="ingredients",
                )
            ],
        )


class StubFieldDecisionService:
    async def decide(self, *, field_plan, candidate_matrices, trace_id: str) -> FieldDecisionOutcome:
        del trace_id
        matrix = candidate_matrices[0]
        return FieldDecisionOutcome(
            field_key=field_plan.field_key,
            recognized_text=matrix.provider_results[0].text,
            confidence=0.97,
            decision_reason="provider_consensus_selected:1:0.97",
            selected_candidate_id=matrix.candidate.candidate_id,
            selected_provider_name=matrix.provider_results[0].provider_name,
            bounding_box=matrix.candidate.bounding_box,
            disagreeing_providers=[],
            provider_results=matrix.provider_results,
        )


class FakeFunctionTool:
    def __init__(self, func):
        self._func = func
        self.__name__ = func.__name__

    async def invoke(self, *args, **kwargs):
        return await self._func(*args, **kwargs)


async def test_field_runtime_consumes_document_prefetched_capture_without_manager_agent() -> None:
    runtime = OpenAiAgentsFieldWorkflowRuntime(
        prompt_registry=StubPromptRegistry(),
        model_config=_AgentModelConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            model="test-model",
            api_mode="responses",
            timeout_seconds=30.0,
        ),
        providers=[],
        provider_fanout_service=StubProviderFanoutService(),
        field_decision_service=StubFieldDecisionService(),
        field_ambiguity_audit_service=FieldAmbiguityAuditService(
            glyph_window_localizer=ProjectionGlyphWindowLocalizer(),
            enabled=False,
        ),
        glyph_pixel_refiners={},
    )
    candidate = RegionCandidate(
        candidate_id="ingredients-candidate",
        bounding_box=BoundingBox(left=10, top=20, width=120, height=40),
        score=0.98,
        rationale="字段正文区域",
    )
    crop = await StubLosslessRegionCropper().crop(
        image_bytes=b"page-image",
        image_mime_type="image/png",
        candidate=candidate,
    )
    execution = await runtime.run_field(
        field_capture=PreparedFieldCapture(
            field_plan=AgentFieldPlan(field_key="ingredients"),
            candidate_attempts=[[candidate]],
            planned_captures=[PlannedFieldCapture(candidate=candidate, crop=crop)],
        ),
        trace_id="trace_1",
        debug=True,
    )

    assert execution.decision.recognized_text == "配料：饮用水、白砂糖"
    assert [result.provider_name for result in execution.decision.provider_results] == ["kimi"]
    provider_result = execution.decision.provider_results[0]
    assert provider_result.provider_request_id == "req-kimi-1"
    assert provider_result.provider_output_preview == (
        '{"text":"配料：饮用水，白砂糖","confidence":0.97,"rationale":"字符清晰"}'
    )
    assert provider_result.provider_output_sha256 is not None
    assert execution.manager_notes == "document_capture:prefetched"


async def test_field_runtime_preserves_invalid_provider_output_diagnostic() -> None:
    runtime = OpenAiAgentsFieldWorkflowRuntime(
        prompt_registry=StubPromptRegistry(),
        model_config=_AgentModelConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            model="test-model",
            api_mode="responses",
            timeout_seconds=30.0,
        ),
        providers=[],
        provider_fanout_service=InvalidOutputProviderFanoutService(),
        field_decision_service=StubFieldDecisionService(),
        field_ambiguity_audit_service=FieldAmbiguityAuditService(
            glyph_window_localizer=ProjectionGlyphWindowLocalizer(),
            enabled=False,
        ),
        glyph_pixel_refiners={},
    )
    candidate = RegionCandidate(
        candidate_id="ingredients-candidate",
        bounding_box=BoundingBox(left=10, top=20, width=120, height=40),
        score=0.98,
        rationale="字段正文区域",
    )
    crop = await StubLosslessRegionCropper().crop(
        image_bytes=b"page-image",
        image_mime_type="image/png",
        candidate=candidate,
    )

    execution = await runtime.run_field(
        field_capture=PreparedFieldCapture(
            field_plan=AgentFieldPlan(field_key="ingredients"),
            candidate_attempts=[[candidate]],
            planned_captures=[PlannedFieldCapture(candidate=candidate, crop=crop)],
        ),
        trace_id="trace_invalid",
        debug=True,
    )

    provider_result = execution.decision.provider_results[0]
    assert provider_result.rationale == "provider_output_invalid"
    assert provider_result.error_message is not None
    assert provider_result.provider_request_id == "req-invalid-1"
    assert provider_result.provider_output_preview == "这不是约定的 JSON"


async def test_document_capture_runtime_builds_typed_metrics_and_deduplicates_candidates() -> None:
    runtime = OpenAiDocumentFieldCaptureRuntime(
        prompt_registry=StubPromptRegistry(),
        document_region_planner=StubRegionDetector(),
        lossless_region_cropper=StubLosslessRegionCropper(),
    )

    bundle = await runtime.prepare_document(
        field_plans=[AgentFieldPlan(field_key="ingredients")],
        image_bytes=_png_bytes(),
        image_mime_type="image/png",
        trace_id="trace_capture",
        debug=True,
    )

    assert len(bundle.prepared_fields) == 1
    assert len(bundle.prepared_fields[0].planned_captures) == 1
    assert [metric.stage_name for metric in bundle.stage_metrics] == [
        "document_field_capture_plan",
        "field_region_crop",
    ]
    assert bundle.capture_sheet_png is not None


async def test_document_capture_runtime_resolves_normalized_long_text_before_pixel_padding() -> None:
    runtime = OpenAiDocumentFieldCaptureRuntime(
        prompt_registry=StubPromptRegistry(),
        document_region_planner=NormalizedLongTextRegionPlanner(),
        lossless_region_cropper=PillowLosslessRegionCropper(),
    )

    bundle = await runtime.prepare_document(
        field_plans=[AgentFieldPlan(field_key="ingredients")],
        image_bytes=_png_bytes(),
        image_mime_type="image/png",
        trace_id="trace_normalized_capture",
        debug=True,
    )

    capture = bundle.prepared_fields[0].planned_captures[0]
    assert capture.candidate.bounding_box == BoundingBox(left=44.0, top=8.0, width=152.0, height=80.0)
    assert capture.crop is not None
    assert capture.crop.width == 152
    assert capture.crop.height == 80
    assert capture.crop.bounding_box == BoundingBox(left=44.0, top=8.0, width=152.0, height=80.0)


async def test_document_capture_runtime_records_crop_failure_without_crashing() -> None:
    runtime = OpenAiDocumentFieldCaptureRuntime(
        prompt_registry=StubPromptRegistry(),
        document_region_planner=StubRegionDetector(),
        lossless_region_cropper=FailingLosslessRegionCropper(),
    )

    bundle = await runtime.prepare_document(
        field_plans=[AgentFieldPlan(field_key="serial_code")],
        image_bytes=_png_bytes(),
        image_mime_type="image/png",
        trace_id="trace_crop_failure",
        debug=False,
    )

    capture = bundle.prepared_fields[0].planned_captures[0]
    assert capture.crop is None
    assert capture.crop_error == "crop failed"
    assert bundle.stage_metrics[-1].status == "failed"
    assert bundle.capture_sheet_png is None


async def test_document_capture_runtime_skips_planner_for_empty_field_list() -> None:
    runtime = OpenAiDocumentFieldCaptureRuntime(
        prompt_registry=StubPromptRegistry(),
        document_region_planner=StubRegionDetector(),
        lossless_region_cropper=StubLosslessRegionCropper(),
    )

    bundle = await runtime.prepare_document(
        field_plans=[],
        image_bytes=_png_bytes(),
        image_mime_type="image/png",
        trace_id="trace_empty",
        debug=False,
    )

    assert bundle.plan.fields == []
    assert bundle.prepared_fields == []
    assert bundle.stage_metrics == []
