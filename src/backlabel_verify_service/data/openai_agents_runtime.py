from __future__ import annotations

import json
import os
from dataclasses import dataclass
import io
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from PIL import Image, ImageDraw

from backlabel_verify_service.application.field_ambiguity_audit_service import FieldAmbiguityAuditService
from backlabel_verify_service.application.field_decision_service import FieldDecisionService
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    DocumentFieldCaptureBundle,
    FieldAgentExecution,
    PlannedFieldCapture,
    PreparedFieldCapture,
    PromptManifestEntry,
    ProviderRegionOcrResult,
    RefereeDecision,
    RegionCandidate,
    VisionModelRequest,
)
from backlabel_verify_service.application.provider_fanout_service import ProviderFanoutService
from backlabel_verify_service.application.provider_ocr_policy import parse_provider_ocr_output
from backlabel_verify_service.data.glyph_pixel_refiner import build_glyph_pixel_refiner_for_client
from backlabel_verify_service.data.glyph_window_localizer import ProjectionGlyphWindowLocalizer
from backlabel_verify_service.data.agent_env_config import (
    agent_audit_confusion_sets,
    agent_enable_pixel_audit,
    agent_logprob_margin_threshold,
    agent_max_locate_attempts,
    agent_max_locate_candidates,
    agent_max_ocr_candidates,
    agent_pixel_refine_max_calls_per_field,
    agent_pixel_refine_padding_px,
)
from backlabel_verify_service.data.openai_json_compat import (
    ensure_json_prompt_for_dashscope,
    is_dashscope_base_url,
    strip_json_markdown_fences,
)
from backlabel_verify_service.data.openai_agent_tools import (
    _LONG_TEXT_FIELD_KEYS,
    build_referee_vision_runtime,
)
from backlabel_verify_service.observability.langsmith_tracing import bind_run_metadata, traceable_stage
from backlabel_verify_service.observability.token_usage_collector import (
    activate_token_usage_collector,
    get_token_usage_collector,
    reset_token_usage_collector,
)
from backlabel_verify_service.application.ports import (
    DocumentRegionPlanner,
    GlyphPixelRefiner,
    LosslessRegionCropper,
    PromptRegistry,
    VisionModelClient,
)
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.domain.verification import normalize_text


class _RefereeToolOutput(BaseModel):
    final_text: str
    confidence: float
    rationale: str
    selected_candidate_id: str | None = None
    selected_provider_name: str | None = None
    disagreeing_providers: list[str] = Field(default_factory=list)


class _RefereeAgentOutput(_RefereeToolOutput):
    pass


_FIELD_REFEREE_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "finalText": {"type": "string"},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
        "selectedCandidateId": {"type": "string"},
        "selectedProviderName": {"type": "string"},
        "disagreeingProviders": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["finalText", "confidence", "rationale", "disagreeingProviders"],
    "additionalProperties": False,
}


def _parse_referee_agent_output(output: object) -> _RefereeAgentOutput:
    if isinstance(output, _RefereeAgentOutput):
        return output
    if isinstance(output, str):
        normalized_text = strip_json_markdown_fences(output)
        if not normalized_text:
            raise RuntimeError("field_referee 输出不是合法 JSON: 空响应")
        try:
            payload: dict[str, object] = json.loads(normalized_text)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"field_referee 输出不是合法 JSON: {error}") from error
    elif isinstance(output, dict):
        payload = output
    else:
        raise RuntimeError("field_referee 输出类型不合法")

    normalized = {
        "final_text": payload.get("finalText")
        or payload.get("selectedText")
        or payload.get("text")
        or "",
        "confidence": payload.get("confidence", 0.5),
        "rationale": payload.get("rationale") or payload.get("reason") or "",
        "selected_candidate_id": payload.get("selectedCandidateId") or payload.get("selected_candidate_id"),
        "selected_provider_name": payload.get("selectedProviderName")
        or payload.get("selectedProvider")
        or payload.get("selected_provider_name"),
        "disagreeing_providers": payload.get("disagreeingProviders")
        or payload.get("disagreeing_providers")
        or [],
    }
    return _RefereeAgentOutput.model_validate(normalized)


@dataclass(slots=True, frozen=True)
class _AgentModelConfig:
    api_key: str
    base_url: str
    model: str
    api_mode: str
    timeout_seconds: float


class AgentRuntimeFactory:
    def __init__(self, prompt_registry: PromptRegistry) -> None:
        self._prompt_registry = prompt_registry

    def build_referee_gateway(self) -> "OpenAiAgentsRefereeGateway":
        return OpenAiAgentsRefereeGateway(
            prompt_registry=self._prompt_registry,
            model_config=self._resolve_model_config("AGENT_REFEREE", fallback_prefix="AGENT_MANAGER"),
        )

    def build_document_field_capture_runtime(
        self,
        *,
        document_region_planner: DocumentRegionPlanner,
        lossless_region_cropper: LosslessRegionCropper,
    ) -> "OpenAiDocumentFieldCaptureRuntime":
        return OpenAiDocumentFieldCaptureRuntime(
            prompt_registry=self._prompt_registry,
            document_region_planner=document_region_planner,
            lossless_region_cropper=lossless_region_cropper,
        )

    def build_field_workflow_runtime(
        self,
        *,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        field_decision_service: FieldDecisionService,
    ) -> "OpenAiAgentsFieldWorkflowRuntime":
        return OpenAiAgentsFieldWorkflowRuntime(
            prompt_registry=self._prompt_registry,
            model_config=self._resolve_model_config("AGENT_MANAGER"),
            providers=providers,
            provider_fanout_service=provider_fanout_service,
            field_decision_service=field_decision_service,
            field_ambiguity_audit_service=FieldAmbiguityAuditService(
                glyph_window_localizer=ProjectionGlyphWindowLocalizer(),
                margin_threshold=agent_logprob_margin_threshold(),
                confusion_sets=agent_audit_confusion_sets(),
                padding_px=agent_pixel_refine_padding_px(),
                max_calls_per_field=agent_pixel_refine_max_calls_per_field(),
                enabled=agent_enable_pixel_audit(),
            ),
            glyph_pixel_refiners={
                provider.provider_name: build_glyph_pixel_refiner_for_client(
                    client=provider,
                    system_prompt=self._prompt_registry.render("pixel_glyph_refine"),
                )
                for provider in providers
            },
        )

    def _resolve_model_config(self, prefix: str, fallback_prefix: str | None = None) -> _AgentModelConfig:
        def _read(name: str, fallback_name: str | None = None) -> str:
            value = os.getenv(f"{prefix}_{name}", "").strip()
            if value:
                return value
            if fallback_prefix is not None:
                fallback = os.getenv(f"{fallback_prefix}_{name}", "").strip()
                if fallback:
                    return fallback
            return os.getenv(f"OPENAI_{name}", "").strip()

        api_key = _read("API_KEY")
        base_url = _read("BASE_URL") or "https://api.openai.com/v1"
        model = _read("MODEL") or "gpt-5.5"
        api_mode = _read("API_MODE") or "responses"
        if is_dashscope_base_url(base_url) and api_mode == "responses":
            api_mode = "chat_completions"
        raw_timeout = _read("TIMEOUT_SECONDS")
        try:
            timeout_seconds = float(raw_timeout or "60")
        except ValueError:
            timeout_seconds = 60.0
        return _AgentModelConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
            api_mode=api_mode,
            timeout_seconds=timeout_seconds,
        )


class OpenAiAgentsRefereeGateway:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: _AgentModelConfig,
    ) -> None:
        self._prompt_registry = prompt_registry
        self._model_config = model_config

    @traceable_stage("field_referee_decide", run_type="llm")
    async def decide(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidate_matrices: list[CandidateOcrMatrix],
        trace_id: str,
    ) -> RefereeDecision:
        bind_run_metadata(trace_id=trace_id, field_key=field_plan.field_key, stage_name="field_referee_decide")
        payload = self._build_referee_payload(field_plan=field_plan, candidate_matrices=candidate_matrices)
        if is_dashscope_base_url(self._model_config.base_url):
            output = await self._decide_via_generate_json(
                field_plan=field_plan,
                payload=payload,
                trace_id=trace_id,
            )
        else:
            output = await self._decide_via_agents_sdk(
                field_plan=field_plan,
                payload=payload,
                trace_id=trace_id,
            )
        return RefereeDecision(
            final_text=output.final_text,
            confidence=output.confidence,
            rationale=output.rationale,
            selected_candidate_id=output.selected_candidate_id,
            selected_provider_name=output.selected_provider_name,
            disagreeing_providers=list(output.disagreeing_providers),
        )

    def _build_referee_payload(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidate_matrices: list[CandidateOcrMatrix],
    ) -> dict[str, object]:
        return {
            "fieldKey": field_plan.field_key,
            "candidates": [
                {
                    "candidateId": matrix.candidate.candidate_id,
                    "score": matrix.candidate.score,
                    "rationale": matrix.candidate.rationale,
                    "bbox": self._serialize_bbox(
                        matrix.crop.bounding_box if matrix.crop is not None else matrix.candidate.bounding_box
                    ),
                    "providerResults": [
                        {
                            "providerName": result.provider_name,
                            "text": result.text,
                            "confidence": result.confidence,
                            "rationale": result.rationale,
                            "errorMessage": result.error_message,
                        }
                        for result in matrix.provider_results
                    ],
                }
                for matrix in candidate_matrices
            ],
        }

    async def _decide_via_generate_json(
        self,
        *,
        field_plan: AgentFieldPlan,
        payload: dict[str, object],
        trace_id: str,
    ) -> _RefereeAgentOutput:
        del trace_id
        runtime = build_referee_vision_runtime()
        system_prompt = self._agent_instructions("field_referee")
        user_prompt = self._agent_user_input(json.dumps(payload, ensure_ascii=False))
        payload_text = await runtime.generate_json_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema_name="field_referee_decision",
            json_schema=_FIELD_REFEREE_JSON_SCHEMA,
        )
        return _parse_referee_agent_output(payload_text)

    async def _decide_via_agents_sdk(
        self,
        *,
        field_plan: AgentFieldPlan,
        payload: dict[str, object],
        trace_id: str,
    ) -> _RefereeAgentOutput:
        Agent, Runner, ModelSettings = self._import_agents()
        referee_agent_kwargs: dict[str, object] = {
            "name": "Field Referee Agent",
            "instructions": self._agent_instructions("field_referee"),
            "model": self._build_model(),
            "model_settings": ModelSettings(
                parallel_tool_calls=False,
                metadata={
                    "task_trace_id": trace_id,
                    "agent_role": "field_referee",
                    "field_key": field_plan.field_key,
                },
            ),
            "output_type": _RefereeAgentOutput,
        }
        agent = Agent(**referee_agent_kwargs)
        result = await Runner.run(
            agent,
            self._agent_user_input(json.dumps(payload, ensure_ascii=False)),
            max_turns=4,
        )
        return _parse_referee_agent_output(result.final_output)

    def _build_model(self) -> Any:
        return _build_agents_model(self._model_config)

    def _agent_instructions(self, prompt_name: str) -> str:
        instructions, _ = ensure_json_prompt_for_dashscope(
            base_url=self._model_config.base_url,
            system_prompt=self._prompt_registry.render(prompt_name),
            user_prompt="",
        )
        return instructions

    def _agent_user_input(self, user_prompt: str) -> str:
        _, user_prompt = ensure_json_prompt_for_dashscope(
            base_url=self._model_config.base_url,
            system_prompt="",
            user_prompt=user_prompt,
        )
        return user_prompt

    def _import_agents(self) -> tuple[Any, Any, Any]:
        try:
            from agents import Agent, ModelSettings, Runner
        except ImportError as error:
            raise RuntimeError("缺少 openai-agents 依赖，无法启用 field_referee") from error
        return Agent, Runner, ModelSettings

    def _serialize_bbox(self, bbox: BoundingBox) -> dict[str, float]:
        return {
            "left": bbox.left,
            "top": bbox.top,
            "width": bbox.width,
            "height": bbox.height,
        }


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
        stage_metric_payloads = [
            _build_metric_payload(
                stage_name="document_field_capture_plan",
                provider_name=self._document_region_planner.provider_name,
                status="succeeded",
                duration_ms=(perf_counter() - started_at) * 1000,
            )
        ]

        prepared_fields: list[PreparedFieldCapture] = []
        capture_sheet_items: list[tuple[str, RegionCandidate]] = []
        for field_plan in field_plans:
            plan_field = next((item for item in plan.fields if item.field_key == field_plan.field_key), None)
            candidates = plan_field.candidates if plan_field is not None else []
            deduped_candidates = self._dedupe_candidates(field_plan=field_plan, candidates=candidates)
            planned_captures: list[PlannedFieldCapture] = []
            for candidate in deduped_candidates:
                crop_started_at = perf_counter()
                padded_candidate = self._expand_candidate(field_plan=field_plan, candidate=candidate)
                try:
                    crop = await self._lossless_region_cropper.crop(
                        image_bytes=image_bytes,
                        image_mime_type=image_mime_type,
                        candidate=padded_candidate,
                    )
                    planned_captures.append(PlannedFieldCapture(candidate=padded_candidate, crop=crop))
                    capture_sheet_items.append((field_plan.field_key, padded_candidate))
                    stage_metric_payloads.append(
                        _build_metric_payload(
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
                    stage_metric_payloads.append(
                        _build_metric_payload(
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
            stage_metric_payloads=stage_metric_payloads,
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
    ) -> RegionCandidate:
        bbox = candidate.bounding_box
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


class OpenAiAgentsFieldWorkflowRuntime:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: _AgentModelConfig,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        field_decision_service: FieldDecisionService,
        field_ambiguity_audit_service: FieldAmbiguityAuditService,
        glyph_pixel_refiners: dict[str, GlyphPixelRefiner | None],
    ) -> None:
        self._prompt_registry = prompt_registry
        self._model_config = model_config
        self._providers = list(providers)
        self._provider_fanout_service = provider_fanout_service
        self._field_decision_service = field_decision_service
        self._field_ambiguity_audit_service = field_ambiguity_audit_service
        self._glyph_pixel_refiners = dict(glyph_pixel_refiners)

    @traceable_stage("field_run", run_type="chain")
    async def run_field(
        self,
        *,
        field_capture: PreparedFieldCapture,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        bind_run_metadata(trace_id=trace_id, field_key=field_capture.field_plan.field_key)
        del debug
        token_ctx = activate_token_usage_collector()
        try:
            return await self._run_field_workflow(
                field_capture=field_capture,
                trace_id=trace_id,
            )
        finally:
            reset_token_usage_collector(token_ctx)

    async def _run_field_workflow(
        self,
        *,
        field_capture: PreparedFieldCapture,
        trace_id: str,
    ) -> FieldAgentExecution:
        field_plan = field_capture.field_plan
        max_ocr_candidates = agent_max_ocr_candidates()
        candidate_attempts = list(field_capture.candidate_attempts)
        candidate_by_id: dict[str, PlannedFieldCapture] = {
            item.candidate.candidate_id: item for item in field_capture.planned_captures
        }
        matrix_by_candidate_id: dict[str, CandidateOcrMatrix] = {}
        stage_metric_payloads: list[dict[str, object]] = []
        selected_candidate_ids = self._select_top_candidate_ids(
            {candidate_id: capture.candidate for candidate_id, capture in candidate_by_id.items()},
            limit=max_ocr_candidates,
        )
        for candidate_id in selected_candidate_ids:
            matrix = matrix_by_candidate_id.get(candidate_id)
            if matrix is None:
                matrix = await self._build_candidate_matrix(
                    field_plan=field_plan,
                    planned_capture=candidate_by_id[candidate_id],
                    trace_id=trace_id,
                    stage_metric_payloads=stage_metric_payloads,
                )
                matrix_by_candidate_id[candidate_id] = matrix
        referee_started_at = perf_counter()
        decision = await self._field_decision_service.decide(
            field_plan=field_plan,
            candidate_matrices=[
                matrix_by_candidate_id[candidate_id]
                for candidate_id in selected_candidate_ids
                if candidate_id in matrix_by_candidate_id
            ],
            trace_id=trace_id,
        )
        stage_metric_payloads.append(
            self._metric_payload(
                stage_name="field_referee_decision",
                provider_name="field-referee",
                status="succeeded",
                duration_ms=(perf_counter() - referee_started_at) * 1000,
                block_id=field_plan.field_key,
            )
        )
        collector = get_token_usage_collector()
        if collector is not None:
            for record in collector.drain():
                stage_metric_payloads.append(
                    self._metric_payload(
                        stage_name=record.stage_name,
                        provider_name=record.provider_name,
                        status="succeeded",
                        duration_ms=0.0,
                        block_id=field_plan.field_key,
                        prompt_tokens=record.prompt_tokens,
                        completion_tokens=record.completion_tokens,
                    )
                )
        return FieldAgentExecution(
            field_plan=field_plan,
            candidate_attempts=candidate_attempts,
            candidate_matrices=list(matrix_by_candidate_id.values()),
            decision=decision,
            manager_notes="document_capture:prefetched",
            stage_metric_payloads=stage_metric_payloads,
        )

    async def _build_candidate_matrix(
        self,
        *,
        field_plan: AgentFieldPlan,
        planned_capture: PlannedFieldCapture,
        trace_id: str,
        stage_metric_payloads: list[dict[str, object]],
    ) -> CandidateOcrMatrix:
        candidate = planned_capture.candidate
        crop = planned_capture.crop
        if crop is None:
            return CandidateOcrMatrix(
                candidate=candidate,
                crop=None,
                provider_results=[],
                crop_error=planned_capture.crop_error,
            )
        request = VisionModelRequest(
            system_prompt=self._prompt_registry.render("provider_region_ocr"),
            user_prompt=f"字段名：{field_plan.field_key}\n请返回该字段区域图的最终文字。",
            image_bytes=crop.image_bytes,
            image_mime_type=crop.image_mime_type,
            json_schema_name="field_region_ocr",
            json_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["text", "confidence"],
                "additionalProperties": False,
            },
            field_key=field_plan.field_key,
        )
        responses, metrics = await self._provider_fanout_service.execute(
            providers=self._providers,
            request=request,
            stage_name="field_provider_matrix",
            block_id=field_plan.field_key,
        )
        stage_metric_payloads.extend(
            [
                self._metric_payload(
                    stage_name=metric.stage_name,
                    provider_name=metric.provider_name,
                    status=metric.status,
                    duration_ms=metric.duration_ms,
                    block_id=metric.block_id,
                    round_index=metric.round_index,
                    prompt_tokens=getattr(metric, "prompt_tokens", None),
                    completion_tokens=getattr(metric, "completion_tokens", None),
                )
                for metric in metrics
            ]
        )
        provider_results: list[ProviderRegionOcrResult] = []
        for response in responses:
            if response.error_message is not None:
                provider_results.append(
                    ProviderRegionOcrResult(
                        provider_name=response.provider_name,
                        text="",
                        confidence=0.0,
                        rationale="provider_failed",
                        normalized_text="",
                        error_message=response.error_message,
                        provider_tier=getattr(response, "provider_tier", "unknown"),
                        circuit_state=getattr(response, "circuit_state", "unavailable"),
                        provider_inflight=getattr(response, "inflight", 0),
                        provider_wait_timeout_count=getattr(response, "wait_timeout_count", 0),
                        provider_wait_ms=getattr(response, "wait_ms", 0.0),
                    )
                )
                continue
            try:
                payload = parse_provider_ocr_output(response.output_text or "")
            except Exception as error:
                provider_results.append(
                    ProviderRegionOcrResult(
                        provider_name=response.provider_name,
                        text="",
                        confidence=0.0,
                        rationale="provider_output_invalid",
                        normalized_text="",
                        error_message=str(error),
                        provider_tier=getattr(response, "provider_tier", "unknown"),
                        circuit_state=getattr(response, "circuit_state", "unavailable"),
                        provider_inflight=getattr(response, "inflight", 0),
                        provider_wait_timeout_count=getattr(response, "wait_timeout_count", 0),
                        provider_wait_ms=getattr(response, "wait_ms", 0.0),
                    )
                )
                continue
            provider_results.append(
                ProviderRegionOcrResult(
                    provider_name=response.provider_name,
                    text=payload.text,
                    confidence=payload.confidence,
                    rationale=payload.rationale,
                    normalized_text=normalize_text(payload.text),
                    raw_text=payload.text,
                    provider_tier=getattr(response, "provider_tier", "unknown"),
                    circuit_state=getattr(response, "circuit_state", "unavailable"),
                    provider_inflight=getattr(response, "inflight", 0),
                    provider_wait_timeout_count=getattr(response, "wait_timeout_count", 0),
                    provider_wait_ms=getattr(response, "wait_ms", 0.0),
                )
            )
        audited_results: list[ProviderRegionOcrResult] = []
        for result, response in zip(provider_results, responses, strict=False):
            if response.error_message is not None:
                audited_results.append(result)
                continue
            audited_result, audit_metric_payloads = await self._field_ambiguity_audit_service.audit_provider_result(
                field_plan=field_plan,
                provider_name=result.provider_name,
                text=result.text,
                confidence=result.confidence,
                rationale=result.rationale,
                normalized_text=result.normalized_text,
                token_logprobs=getattr(response, "token_logprobs", []),
                supports_logprobs=bool(getattr(response, "supports_logprobs", False)),
                image_bytes=crop.image_bytes,
                image_mime_type=crop.image_mime_type,
                trace_id=trace_id,
                refiner=self._glyph_pixel_refiners.get(result.provider_name),
                provider_tier=result.provider_tier,
                circuit_state=result.circuit_state,
                provider_inflight=result.provider_inflight,
                provider_wait_timeout_count=result.provider_wait_timeout_count,
                provider_wait_ms=result.provider_wait_ms,
            )
            audited_results.append(audited_result)
            stage_metric_payloads.extend(audit_metric_payloads)
        return CandidateOcrMatrix(
            candidate=candidate,
            crop=crop,
            provider_results=audited_results,
        )

    def _build_model(self) -> Any:
        return _build_agents_model(self._model_config)

    def _agent_instructions(self, prompt_name: str) -> str:
        instructions, _ = ensure_json_prompt_for_dashscope(
            base_url=self._model_config.base_url,
            system_prompt=self._prompt_registry.render(prompt_name),
            user_prompt="",
        )
        return instructions

    def _agent_user_input(self, user_prompt: str) -> str:
        _, user_prompt = ensure_json_prompt_for_dashscope(
            base_url=self._model_config.base_url,
            system_prompt="",
            user_prompt=user_prompt,
        )
        return user_prompt

    def _import_agents(self) -> tuple[Any, Any, Any, Any]:
        try:
            from agents import Agent, ModelSettings, Runner, function_tool
        except ImportError as error:
            raise RuntimeError("缺少 openai-agents 依赖，无法启用 field_manager") from error
        return Agent, Runner, ModelSettings, function_tool

    def _serialize_bbox(self, bbox: BoundingBox) -> dict[str, float]:
        return {
            "left": bbox.left,
            "top": bbox.top,
            "width": bbox.width,
            "height": bbox.height,
        }

    def _metric_payload(
        self,
        *,
        stage_name: str,
        provider_name: str,
        status: str,
        duration_ms: float,
        block_id: str | None = None,
        round_index: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, object]:
        return {
            "stage_name": stage_name,
            "provider_name": provider_name,
            "status": status,
            "duration_ms": duration_ms,
            "block_id": block_id,
            "round_index": round_index,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    @staticmethod
    def _select_top_candidate_ids(
        candidate_by_id: dict[str, RegionCandidate],
        *,
        limit: int,
    ) -> list[str]:
        ranked = sorted(candidate_by_id.values(), key=lambda candidate: candidate.score, reverse=True)
        return [candidate.candidate_id for candidate in ranked[:limit]]


def _build_agents_model(model_config: _AgentModelConfig) -> Any:
    if not model_config.api_key:
        raise RuntimeError("缺少 AGENT_MANAGER_API_KEY / AGENT_REFEREE_API_KEY / OPENAI_API_KEY，无法启用 Agents SDK")
    try:
        from openai import AsyncOpenAI
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
        from agents.models.openai_responses import OpenAIResponsesModel
    except ImportError as error:
        raise RuntimeError("缺少 openai 或 openai-agents 依赖，无法构造 Agents SDK 模型") from error

    client = AsyncOpenAI(
        api_key=model_config.api_key,
        base_url=model_config.base_url,
        timeout=model_config.timeout_seconds,
    )
    if model_config.api_mode == "chat_completions":
        return OpenAIChatCompletionsModel(model=model_config.model, openai_client=client)
    if model_config.api_mode == "responses":
        return OpenAIResponsesModel(model=model_config.model, openai_client=client)
    raise RuntimeError(f"不支持的 Agents SDK 模型模式: {model_config.api_mode}")
