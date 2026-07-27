from __future__ import annotations

import pytest

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    LosslessCropResult,
    ProviderRegionOcrResult,
)
from backlabel_verify_service.data.agent_referee_gateway import (
    OpenAiAgentsRefereeGateway,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
)
from backlabel_verify_service.data.openai_agents_runtime import (
    _parse_referee_agent_output,
)
from backlabel_verify_service.domain.models import BoundingBox


def test_parse_referee_agent_output_accepts_alias_fields() -> None:
    output = _parse_referee_agent_output(
        '{"selectedText":"净含量：600mL","confidence":0.9,"reason":"ok","selectedProvider":"qwen","selectedCandidateId":"cand-1","disagreeingProviders":["vllm_a"]}'
    )
    assert output.final_text == "净含量：600mL"
    assert output.selected_provider_name == "qwen"
    assert output.rationale == "ok"


def test_parse_referee_agent_output_strips_markdown_fence() -> None:
    output = _parse_referee_agent_output(
        '```json\n{"finalText":"保质期：12个月","confidence":0.8,"rationale":"ok","disagreeingProviders":[]}\n```'
    )
    assert output.final_text == "保质期：12个月"


def test_parse_referee_agent_output_accepts_nullable_selection_fields() -> None:
    output = _parse_referee_agent_output(
        '{"finalText":"配料：水","confidence":0.7,"rationale":"provider_conflict","selectedCandidateId":null,"selectedProviderName":null,"disagreeingProviders":["kimi"]}'
    )
    assert output.selected_candidate_id is None
    assert output.selected_provider_name is None


def test_parse_referee_agent_output_rejects_empty_string() -> None:
    with pytest.raises(RuntimeError, match="空响应"):
        _parse_referee_agent_output("")


class _StubPromptRegistry:
    def render(self, prompt_name: str) -> str:
        return prompt_name


async def test_referee_gateway_generate_json_smoke_uses_strict_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _StubRuntime:
        async def generate_json_text(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            json_schema_name: str,
            json_schema: dict[str, object],
        ) -> str:
            captured["system_prompt"] = system_prompt
            captured["user_prompt"] = user_prompt
            captured["json_schema_name"] = json_schema_name
            captured["json_schema"] = json_schema
            return (
                '{"finalText":"配料：水","confidence":0.72,"rationale":"provider_consensus",'
                '"selectedCandidateId":null,"selectedProviderName":null,"disagreeingProviders":["kimi"]}'
            )

    monkeypatch.setattr(
        "backlabel_verify_service.data.agent_referee_gateway.build_referee_vision_runtime",
        lambda _model_config: _StubRuntime(),
    )

    gateway = OpenAiAgentsRefereeGateway(
        prompt_registry=_StubPromptRegistry(),
        model_config=AgentModelSettings(
            api_key="secret",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            model="qwen3.7-plus",
            api_mode="chat_completions",
            timeout_seconds=30.0,
        ),
    )

    decision = await gateway.decide(
        field_plan=AgentFieldPlan(field_key="ingredients"),
        candidate_matrices=[
            CandidateOcrMatrix(
                candidate=type(
                    "Candidate",
                    (),
                    {
                        "candidate_id": "cand-1",
                        "score": 0.95,
                        "rationale": "主候选",
                        "bounding_box": BoundingBox(left=10, top=20, width=120, height=40),
                    },
                )(),
                crop=LosslessCropResult(
                    candidate_id="cand-1",
                    image_bytes=b"crop",
                    image_mime_type="image/png",
                    width=120,
                    height=40,
                    bounding_box=BoundingBox(left=10, top=20, width=120, height=40),
                ),
                provider_results=[
                    ProviderRegionOcrResult(
                        provider_name="kimi",
                        text="配料：水",
                        confidence=0.72,
                        rationale="可读",
                        normalized_text="配料：水",
                    )
                ],
            )
        ],
        trace_id="trace-referee-smoke",
    )

    assert captured["json_schema_name"] == "field_referee_decision"
    assert captured["json_schema"] == {
        "type": "object",
        "properties": {
            "finalText": {"type": "string"},
            "confidence": {"type": "number"},
            "rationale": {"type": "string"},
            "selectedCandidateId": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "selectedProviderName": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "disagreeingProviders": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "finalText",
            "confidence",
            "rationale",
            "selectedCandidateId",
            "selectedProviderName",
            "disagreeingProviders",
        ],
        "additionalProperties": False,
    }
    assert "json" in str(captured["system_prompt"]).lower()
    assert "json" in str(captured["user_prompt"]).lower()
    assert decision.final_text == "配料：水"
    assert decision.selected_candidate_id is None
    assert decision.selected_provider_name is None
