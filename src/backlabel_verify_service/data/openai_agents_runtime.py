from __future__ import annotations

import json
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backlabel_verify_service.application.field_ambiguity_audit_service import FieldAmbiguityAuditService
from backlabel_verify_service.application.field_decision_service import FieldDecisionService
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    FieldAgentExecution,
    PromptManifestEntry,
    ProviderRegionOcrResult,
    RefereeDecision,
    RegionCandidate,
    VisionModelRequest,
)
from backlabel_verify_service.application.provider_fanout_service import ProviderFanoutService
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
    GlyphPixelRefiner,
    LosslessRegionCropper,
    PromptRegistry,
    RegionDetector,
    VisionModelClient,
)
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.domain.verification import normalize_text


class _RegionCandidatePayload(BaseModel):
    candidate_id: str = Field(alias="candidateId")
    score: float
    rationale: str
    bbox: dict[str, float]


class _LocateToolOutput(BaseModel):
    candidates: list[_RegionCandidatePayload]


class _ProviderResultPayload(BaseModel):
    provider_name: str = Field(alias="providerName")
    text: str
    confidence: float
    rationale: str
    error_message: str | None = Field(default=None, alias="errorMessage")


class _ParallelOcrCandidatePayload(BaseModel):
    candidate_id: str = Field(alias="candidateId")
    provider_results: list[_ProviderResultPayload] = Field(alias="providerResults")


class _ParallelOcrToolOutput(BaseModel):
    candidates: list[_ParallelOcrCandidatePayload]


class _RefereeToolOutput(BaseModel):
    final_text: str = Field(alias="finalText")
    confidence: float
    rationale: str
    selected_candidate_id: str | None = Field(default=None, alias="selectedCandidateId")
    selected_provider_name: str | None = Field(default=None, alias="selectedProviderName")
    disagreeing_providers: list[str] = Field(default_factory=list, alias="disagreeingProviders")


class _ManagerAgentOutput(BaseModel):
    field_key: str = Field(alias="fieldKey")
    manager_notes: str | None = Field(default=None, alias="managerNotes")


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
        "finalText": payload.get("finalText")
        or payload.get("selectedText")
        or payload.get("text")
        or "",
        "confidence": payload.get("confidence", 0.5),
        "rationale": payload.get("rationale") or payload.get("reason") or "",
        "selectedCandidateId": payload.get("selectedCandidateId") or payload.get("selected_candidate_id"),
        "selectedProviderName": payload.get("selectedProviderName")
        or payload.get("selectedProvider")
        or payload.get("selected_provider_name"),
        "disagreeingProviders": payload.get("disagreeingProviders")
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

    def build_field_workflow_runtime(
        self,
        *,
        region_detector: RegionDetector,
        lossless_region_cropper: LosslessRegionCropper,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        field_decision_service: FieldDecisionService,
    ) -> "OpenAiAgentsFieldWorkflowRuntime":
        return OpenAiAgentsFieldWorkflowRuntime(
            prompt_registry=self._prompt_registry,
            model_config=self._resolve_model_config("AGENT_MANAGER"),
            region_detector=region_detector,
            lossless_region_cropper=lossless_region_cropper,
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


class OpenAiAgentsFieldWorkflowRuntime:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: _AgentModelConfig,
        region_detector: RegionDetector,
        lossless_region_cropper: LosslessRegionCropper,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        field_decision_service: FieldDecisionService,
        field_ambiguity_audit_service: FieldAmbiguityAuditService,
        glyph_pixel_refiners: dict[str, GlyphPixelRefiner | None],
    ) -> None:
        self._prompt_registry = prompt_registry
        self._model_config = model_config
        self._region_detector = region_detector
        self._lossless_region_cropper = lossless_region_cropper
        self._providers = list(providers)
        self._provider_fanout_service = provider_fanout_service
        self._field_decision_service = field_decision_service
        self._field_ambiguity_audit_service = field_ambiguity_audit_service
        self._glyph_pixel_refiners = dict(glyph_pixel_refiners)

    @traceable_stage("field_run", run_type="chain")
    async def run_field(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        bind_run_metadata(trace_id=trace_id, field_key=field_plan.field_key, image_mime_type=image_mime_type)
        del debug
        token_ctx = activate_token_usage_collector()
        try:
            return await self._run_field_workflow(
                field_plan=field_plan,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                trace_id=trace_id,
            )
        finally:
            reset_token_usage_collector(token_ctx)

    async def _run_field_workflow(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
    ) -> FieldAgentExecution:
        Agent, Runner, ModelSettings, function_tool = self._import_agents()
        max_locate_attempts = agent_max_locate_attempts()
        max_locate_candidates = agent_max_locate_candidates()
        max_ocr_candidates = agent_max_ocr_candidates()
        candidate_attempts: list[list[RegionCandidate]] = []
        candidate_by_id: dict[str, RegionCandidate] = {}
        matrix_by_candidate_id: dict[str, CandidateOcrMatrix] = {}
        stage_metric_payloads: list[dict[str, object]] = []
        decision_holder: dict[str, Any] = {"decision": None}

        async def locate_field_region_impl() -> _LocateToolOutput:
            """定位当前字段最可能出现的候选区域，只返回区域框与候选说明。"""

            if candidate_by_id:
                return _LocateToolOutput(
                    candidates=[
                        _RegionCandidatePayload(
                            candidateId=candidate.candidate_id,
                            score=candidate.score,
                            rationale=candidate.rationale,
                            bbox=self._serialize_bbox(candidate.bounding_box),
                        )
                        for candidate in candidate_by_id.values()
                    ]
                )
            for attempt_index in range(1, max_locate_attempts + 1):
                started_at = perf_counter()
                detected = await self._region_detector.detect(
                    field_plan=field_plan,
                    image_bytes=image_bytes,
                    image_mime_type=image_mime_type,
                    max_candidates=max_locate_candidates,
                    attempt_index=attempt_index,
                )
                duration_ms = (perf_counter() - started_at) * 1000
                usable_candidates = [candidate for candidate in detected[:max_locate_candidates] if candidate.bounding_box.width > 0 and candidate.bounding_box.height > 0]
                candidate_attempts.append(usable_candidates)
                stage_metric_payloads.append(
                    self._metric_payload(
                        stage_name="field_region_candidates",
                        provider_name=self._region_detector.provider_name,
                        status="succeeded",
                        duration_ms=duration_ms,
                        block_id=field_plan.field_key,
                        round_index=attempt_index,
                    )
                )
                if usable_candidates:
                    for candidate in usable_candidates:
                        existing = candidate_by_id.get(candidate.candidate_id)
                        if existing is None or candidate.score > existing.score:
                            candidate_by_id[candidate.candidate_id] = candidate
                    if field_plan.field_key not in _LONG_TEXT_FIELD_KEYS:
                        break
            return _LocateToolOutput(
                candidates=[
                    _RegionCandidatePayload(
                        candidateId=candidate.candidate_id,
                        score=candidate.score,
                        rationale=candidate.rationale,
                        bbox=self._serialize_bbox(candidate.bounding_box),
                    )
                    for candidate in candidate_by_id.values()
                    ]
                )

        @function_tool
        async def locate_field_region() -> _LocateToolOutput:
            """定位当前字段最可能出现的候选区域，只返回区域框与候选说明。"""

            return await locate_field_region_impl()

        async def parallel_region_ocr_impl(candidate_ids: list[str]) -> _ParallelOcrToolOutput:
            """对指定候选区域做无损裁图，并把每个区域并行送给全部 OCR provider。"""

            if not candidate_by_id:
                await locate_field_region_impl()
            if not candidate_ids:
                candidate_ids = self._select_top_candidate_ids(candidate_by_id, limit=max_ocr_candidates)
            payloads: list[_ParallelOcrCandidatePayload] = []
            for candidate_id in candidate_ids:
                matrix = matrix_by_candidate_id.get(candidate_id)
                if matrix is None:
                    matrix = await self._build_candidate_matrix(
                        field_plan=field_plan,
                        candidate=candidate_by_id[candidate_id],
                        image_bytes=image_bytes,
                        image_mime_type=image_mime_type,
                        trace_id=trace_id,
                        stage_metric_payloads=stage_metric_payloads,
                    )
                    matrix_by_candidate_id[candidate_id] = matrix
                payloads.append(
                    _ParallelOcrCandidatePayload(
                        candidateId=matrix.candidate.candidate_id,
                        providerResults=[
                            _ProviderResultPayload(
                                providerName=result.provider_name,
                                text=result.text,
                                confidence=result.confidence,
                                rationale=result.rationale,
                                errorMessage=result.error_message,
                            )
                            for result in matrix.provider_results
                        ],
                    )
                )
            return _ParallelOcrToolOutput(candidates=payloads)

        @function_tool
        async def parallel_region_ocr(candidate_ids: list[str]) -> _ParallelOcrToolOutput:
            """对指定候选区域做无损裁图，并把每个区域并行送给全部 OCR provider。"""

            return await parallel_region_ocr_impl(candidate_ids)

        async def referee_field_impl(candidate_ids: list[str] | None = None) -> _RefereeToolOutput:
            """对已识别候选做最终择优裁判，不接触 expected text。"""

            if not matrix_by_candidate_id:
                await parallel_region_ocr_impl([])
            selected_matrices = [
                matrix_by_candidate_id[candidate_id]
                for candidate_id in (candidate_ids or list(matrix_by_candidate_id.keys()))
                if candidate_id in matrix_by_candidate_id
            ]
            referee_started_at = perf_counter()
            decision = await self._field_decision_service.decide(
                field_plan=field_plan,
                candidate_matrices=selected_matrices,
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
            decision_holder["decision"] = decision
            return _RefereeToolOutput(
                finalText=decision.recognized_text,
                confidence=decision.confidence,
                rationale=decision.decision_reason,
                selectedCandidateId=decision.selected_candidate_id,
                selectedProviderName=decision.selected_provider_name,
                disagreeingProviders=decision.disagreeing_providers,
            )

        @function_tool
        async def referee_field(candidate_ids: list[str] | None = None) -> _RefereeToolOutput:
            """对已识别候选做最终择优裁判，不接触 expected text。"""

            return await referee_field_impl(candidate_ids)

        manager_agent_kwargs: dict[str, object] = {
            "name": "Field Manager Agent",
            "instructions": self._agent_instructions("agent_manager"),
            "model": self._build_model(),
            "model_settings": ModelSettings(
                parallel_tool_calls=False,
                metadata={
                    "task_trace_id": trace_id,
                    "agent_role": "field_manager",
                    "field_key": field_plan.field_key,
                },
            ),
            "tools": [locate_field_region, parallel_region_ocr, referee_field],
        }
        if not is_dashscope_base_url(self._model_config.base_url):
            manager_agent_kwargs["output_type"] = _ManagerAgentOutput
        if is_dashscope_base_url(self._model_config.base_url):
            # Qwen 在 Agents SDK 多轮 tool calling 上不稳定，直接走确定性三步编排。
            await locate_field_region_impl()
            await parallel_region_ocr_impl([])
            await referee_field_impl(self._select_top_candidate_ids(candidate_by_id, limit=max_ocr_candidates))
            manager_notes = "dashscope:deterministic_field_workflow"
        else:
            manager_agent = Agent(**manager_agent_kwargs)
            manager_input = self._agent_user_input(
                f"字段名：{field_plan.field_key}\n"
                "你必须先定位候选区域，再并行识别候选区域，最后调用 referee_field 输出最终结构化结论。"
            )
            manager_result = await Runner.run(manager_agent, manager_input, max_turns=6)
            manager_output = manager_result.final_output
            if decision_holder["decision"] is None:
                await referee_field_impl(self._select_top_candidate_ids(candidate_by_id, limit=max_ocr_candidates))
            manager_notes = None
            if isinstance(manager_output, _ManagerAgentOutput):
                manager_notes = manager_output.manager_notes
            elif isinstance(manager_output, str) and manager_output.strip():
                manager_notes = manager_output.strip()
        decision = decision_holder["decision"]
        if decision is None:
            raise RuntimeError(f"字段 {field_plan.field_key} 未生成最终裁判")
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
            manager_notes=manager_notes,
            stage_metric_payloads=stage_metric_payloads,
        )

    async def _build_candidate_matrix(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidate: RegionCandidate,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        stage_metric_payloads: list[dict[str, object]],
    ) -> CandidateOcrMatrix:
        crop_started_at = perf_counter()
        try:
            crop = await self._lossless_region_cropper.crop(
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                candidate=candidate,
            )
        except Exception as error:
            duration_ms = (perf_counter() - crop_started_at) * 1000
            stage_metric_payloads.append(
                self._metric_payload(
                    stage_name="field_region_crop",
                    provider_name=self._lossless_region_cropper.provider_name,
                    status="failed",
                    duration_ms=duration_ms,
                    block_id=field_plan.field_key,
                )
            )
            return CandidateOcrMatrix(
                candidate=candidate,
                crop=None,
                provider_results=[],
                crop_error=str(error),
            )

        crop_duration_ms = (perf_counter() - crop_started_at) * 1000
        stage_metric_payloads.append(
            self._metric_payload(
                stage_name="field_region_crop",
                provider_name=self._lossless_region_cropper.provider_name,
                status="succeeded",
                duration_ms=crop_duration_ms,
                block_id=field_plan.field_key,
            )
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
                    )
                )
                continue
            try:
                payload = self._parse_provider_output(response.output_text or "")
            except Exception as error:
                provider_results.append(
                    ProviderRegionOcrResult(
                        provider_name=response.provider_name,
                        text="",
                        confidence=0.0,
                        rationale="provider_output_invalid",
                        normalized_text="",
                        error_message=str(error),
                    )
                )
                continue
            provider_results.append(
                ProviderRegionOcrResult(
                    provider_name=response.provider_name,
                    text=payload["text"],
                    confidence=float(payload["confidence"]),
                    rationale=payload["rationale"],
                    normalized_text=normalize_text(payload["text"]),
                    raw_text=payload["text"],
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
            )
            audited_results.append(audited_result)
            stage_metric_payloads.extend(audit_metric_payloads)
        return CandidateOcrMatrix(
            candidate=candidate,
            crop=crop,
            provider_results=audited_results,
        )

    def _parse_provider_output(self, payload_text: str) -> dict[str, Any]:
        try:
            payload = json.loads(payload_text)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"provider OCR 输出不是合法 JSON: {error}") from error
        required_keys = {"text", "confidence", "rationale"}
        if not required_keys.issubset(payload):
            raise RuntimeError("provider OCR 输出缺少必填字段")
        return {
            "text": str(payload["text"]),
            "confidence": float(payload["confidence"]),
            "rationale": str(payload["rationale"]),
        }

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
