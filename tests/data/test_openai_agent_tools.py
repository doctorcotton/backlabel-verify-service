from __future__ import annotations

from backlabel_verify_service.data.openai_agent_tools import (
    _resolve_vision_api_mode,
    build_field_location_user_prompt,
)


def test_resolve_vision_api_mode_forces_chat_completions_on_dashscope() -> None:
    assert (
        _resolve_vision_api_mode(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            configured_mode="responses",
        )
        == "chat_completions"
    )


def test_build_field_location_user_prompt_includes_field_semantics() -> None:
    prompt = build_field_location_user_prompt(
        field_key="product_type",
        max_candidates=3,
        attempt_index=1,
    )
    assert "product_type" in prompt
    assert "中文品名" in prompt


def test_build_field_location_user_prompt_marks_long_text_fields() -> None:
    prompt = build_field_location_user_prompt(
        field_key="ingredients",
        max_candidates=3,
        attempt_index=2,
    )
    assert "长文本字段" in prompt
