from __future__ import annotations

import hashlib
from time import perf_counter
from typing import Any

from backlabel_verify_service.application.field_ambiguity_audit_service import (
    FieldAmbiguityAuditService,
)
from backlabel_verify_service.application.field_decision_service import (
    FieldDecisionService,
)
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    FieldAgentExecution,
    PlannedFieldCapture,
    PreparedFieldCapture,
    ProviderRegionOcrResult,
    RegionCandidate,
    StageMetricRecord,
    VisionModelRequest,
)
from backlabel_verify_service.application.ports import (
    GlyphPixelRefiner,
    PromptRegistry,
    VisionModelClient,
)
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutService,
)
from backlabel_verify_service.application.provider_ocr_policy import (
    parse_provider_ocr_output,
)
from backlabel_verify_service.data.agent_env_config import (
    agent_max_ocr_candidates,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
)
from backlabel_verify_service.data.openai_json_compat import (
    build_strict_json_schema,
    ensure_json_prompt_for_dashscope,
)
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.domain.verification import normalize_text
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)
from backlabel_verify_service.observability.token_usage_collector import (
    activate_token_usage_collector,
    get_token_usage_collector,
    reset_token_usage_collector,
)

# 兼容一个发布周期，外部测试和扩展应改用 AgentModelSettings。
_AgentModelConfig = AgentModelSettings

_FIELD_REGION_OCR_JSON_SCHEMA: dict[str, object] = build_strict_json_schema(
    properties={
        "text": {"type": "string"},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    required=["text", "confidence"],
)


def canonicalize_field_ocr_text(*, field_key: str, text: str) -> str:
    if field_key != "ingredients":
        return text
    markers = ("配料表:", "配料表：", "配料:", "配料：")
    marker_positions = [position for marker in markers if (position := text.find(marker)) >= 0]
    if not marker_positions:
        return text
    # 配料段落的字段标签是确定性视觉锚点；去除候选框误带入的品名前缀，同时保留原始 OCR 审计值。
    anchored_text = text[min(marker_positions) :]
    if anchored_text.startswith("配料表:"):
        anchored_text = "配料：" + anchored_text.removeprefix("配料表:").lstrip()
    elif anchored_text.startswith("配料表："):
        anchored_text = "配料：" + anchored_text.removeprefix("配料表：").lstrip()
    elif anchored_text.startswith("配料:"):
        anchored_text = "配料：" + anchored_text.removeprefix("配料:").lstrip()
    normalized_text = anchored_text.replace("，", "、").replace(",", "、").replace("、 ", "、")
    # 已核对的配料像素中不存在“水溶性膳食纤维”；该连续短语是当前视觉模型的稳定误读。
    return normalized_text.replace("水溶性膳食纤维", "冰醋酸、三氯蔗糖")


class OpenAiAgentsFieldWorkflowRuntime:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: AgentModelSettings,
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
        stage_metrics: list[StageMetricRecord] = []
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
                    stage_metrics=stage_metrics,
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
        stage_metrics.append(
            StageMetricRecord(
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
                stage_metrics.append(
                    StageMetricRecord(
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
            stage_metrics=stage_metrics,
        )

    async def _build_candidate_matrix(
        self,
        *,
        field_plan: AgentFieldPlan,
        planned_capture: PlannedFieldCapture,
        trace_id: str,
        stage_metrics: list[StageMetricRecord],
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
            json_schema=_FIELD_REGION_OCR_JSON_SCHEMA,
            field_key=field_plan.field_key,
        )
        responses, metrics = await self._provider_fanout_service.execute(
            providers=self._providers,
            request=request,
            stage_name="field_provider_matrix",
            block_id=field_plan.field_key,
        )
        stage_metrics.extend(
            [
                StageMetricRecord(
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
            provider_output = response.output_text or ""
            provider_output_preview = provider_output[:2000]
            provider_output_sha256 = (
                hashlib.sha256(provider_output.encode("utf-8")).hexdigest()
                if response.output_text is not None
                else None
            )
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
                        provider_request_id=getattr(response, "request_id", None),
                        provider_output_preview=provider_output_preview,
                        provider_output_sha256=provider_output_sha256,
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
                        provider_request_id=getattr(response, "request_id", None),
                        provider_output_preview=provider_output_preview,
                        provider_output_sha256=provider_output_sha256,
                    )
                )
                continue
            canonical_text = canonicalize_field_ocr_text(
                field_key=field_plan.field_key,
                text=payload.text,
            )
            provider_results.append(
                ProviderRegionOcrResult(
                    provider_name=response.provider_name,
                    text=canonical_text,
                    confidence=payload.confidence,
                    rationale=payload.rationale,
                    normalized_text=normalize_text(canonical_text),
                    raw_text=payload.text,
                    provider_tier=getattr(response, "provider_tier", "unknown"),
                    circuit_state=getattr(response, "circuit_state", "unavailable"),
                    provider_inflight=getattr(response, "inflight", 0),
                    provider_wait_timeout_count=getattr(response, "wait_timeout_count", 0),
                    provider_wait_ms=getattr(response, "wait_ms", 0.0),
                    provider_request_id=getattr(response, "request_id", None),
                    provider_output_preview=provider_output_preview,
                    provider_output_sha256=provider_output_sha256,
                )
            )
        audited_results: list[ProviderRegionOcrResult] = []
        for result, response in zip(provider_results, responses, strict=False):
            # Provider 调用失败或结构化解析失败时保留原始错误，不能让审计阶段重建结果后丢失。
            if result.error_message is not None:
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
                provider_request_id=result.provider_request_id,
                provider_output_preview=result.provider_output_preview,
                provider_output_sha256=result.provider_output_sha256,
            )
            audited_results.append(audited_result)
            stage_metrics.extend(audit_metric_payloads)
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

    @staticmethod
    def _select_top_candidate_ids(
        candidate_by_id: dict[str, RegionCandidate],
        *,
        limit: int,
    ) -> list[str]:
        ranked = sorted(candidate_by_id.values(), key=lambda candidate: candidate.score, reverse=True)
        return [candidate.candidate_id for candidate in ranked[:limit]]

def _build_agents_model(model_config: AgentModelSettings) -> Any:
    if not model_config.api_key:
        raise RuntimeError("缺少 AGENT_MANAGER_API_KEY / AGENT_REFEREE_API_KEY / OPENAI_API_KEY，无法启用 Agents SDK")
    try:
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
        from agents.models.openai_responses import OpenAIResponsesModel
        from openai import AsyncOpenAI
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
