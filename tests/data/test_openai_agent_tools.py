from __future__ import annotations

from backlabel_verify_service.data.agent_runtime_settings import AgentModelSettings
from backlabel_verify_service.data.document_region_planner_factory import (
    build_document_region_planner,
)
from backlabel_verify_service.data.openai_agent_tools import (
    _resolve_vision_api_mode,
    build_field_location_user_prompt,
)


def test_document_region_planner_uses_explicit_profile_settings(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_LOCATOR_BASE_URL", "https://legacy.invalid/v1")
    planner = build_document_region_planner(
        system_prompt="test",
        model_config=AgentModelSettings(
            api_key="profile-key",
            base_url="https://profile.example/v1",
            model="profile-model",
            api_mode="responses",
            timeout_seconds=45.0,
        ),
    )

    assert planner._runtime._api_key == "profile-key"
    assert planner._runtime._base_url == "https://profile.example/v1"
    assert planner._runtime._model == "profile-model"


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
    assert "配料:" in prompt
    assert "扫码赢" in prompt
