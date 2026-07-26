from __future__ import annotations

import pytest

from backlabel_verify_service.data.openai_agents_runtime import (
    _parse_referee_agent_output,
)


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


def test_parse_referee_agent_output_rejects_empty_string() -> None:
    with pytest.raises(RuntimeError, match="空响应"):
        _parse_referee_agent_output("")
