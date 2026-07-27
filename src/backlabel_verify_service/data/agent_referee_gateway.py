from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    RefereeDecision,
)
from backlabel_verify_service.application.ports import (
    PromptRegistry,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
)
from backlabel_verify_service.data.openai_agent_tools import (
    build_referee_vision_runtime,
)
from backlabel_verify_service.data.openai_json_compat import (
    build_strict_json_schema,
    ensure_json_prompt_for_dashscope,
    is_dashscope_base_url,
    strip_json_markdown_fences,
)
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)

# 兼容一个发布周期，外部测试和扩展应改用 AgentModelSettings。
_AgentModelConfig = AgentModelSettings
class _RefereeToolOutput(BaseModel):
    final_text: str
    confidence: float
    rationale: str
    selected_candidate_id: str | None = None
    selected_provider_name: str | None = None
    disagreeing_providers: list[str] = Field(default_factory=list)


class _RefereeAgentOutput(_RefereeToolOutput):
    pass


_FIELD_REFEREE_JSON_SCHEMA: dict[str, object] = build_strict_json_schema(
    properties={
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
    required=["finalText", "confidence", "rationale", "disagreeingProviders"],
    nullable_optional_fields=["selectedCandidateId", "selectedProviderName"],
)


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

class OpenAiAgentsRefereeGateway:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: AgentModelSettings,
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
        runtime = build_referee_vision_runtime(self._model_config)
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
