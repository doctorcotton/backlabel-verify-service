from __future__ import annotations

from backlabel_verify_service.data.agent_referee_gateway import (
    _FIELD_REFEREE_JSON_SCHEMA,
)
from backlabel_verify_service.data.field_workflow_runtime import (
    _FIELD_REGION_OCR_JSON_SCHEMA,
)
from backlabel_verify_service.data.openai_json_compat import (
    build_strict_json_schema,
    ensure_json_prompt_for_dashscope,
    is_dashscope_base_url,
    strip_json_markdown_fences,
)


def test_is_dashscope_base_url() -> None:
    assert is_dashscope_base_url("https://dashscope.aliyuncs.com/compatible-mode/v1")
    assert not is_dashscope_base_url("https://api.openai.com/v1")


def test_ensure_json_prompt_for_dashscope_appends_hint_to_system_prompt() -> None:
    system_prompt, user_prompt = ensure_json_prompt_for_dashscope(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        system_prompt="你是助手",
        user_prompt="请定位区域",
    )
    assert "json" in system_prompt.lower()
    assert user_prompt == "请定位区域"


def test_ensure_json_prompt_for_dashscope_appends_hint_to_user_prompt_when_system_empty() -> None:
    system_prompt, user_prompt = ensure_json_prompt_for_dashscope(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        system_prompt="",
        user_prompt="请输出结果",
    )
    assert system_prompt == ""
    assert "json" in user_prompt.lower()


def test_ensure_json_prompt_for_dashscope_skips_non_dashscope() -> None:
    system_prompt, user_prompt = ensure_json_prompt_for_dashscope(
        base_url="https://api.openai.com/v1",
        system_prompt="你是助手",
        user_prompt="请输出",
    )
    assert system_prompt == "你是助手"
    assert user_prompt == "请输出"


def test_strip_json_markdown_fences() -> None:
    assert strip_json_markdown_fences('```json\n{"finalText":"ok"}\n```') == '{"finalText":"ok"}'


def test_build_strict_json_schema_promotes_optional_nullable_fields() -> None:
    schema = build_strict_json_schema(
        properties={
            "text": {"type": "string"},
            "candidateId": {"type": "string"},
        },
        required=["text"],
        nullable_optional_fields=["candidateId"],
    )

    assert schema["required"] == ["text", "candidateId"]
    assert schema["properties"]["candidateId"] == {
        "anyOf": [
            {"type": "string"},
            {"type": "null"},
        ]
    }


def test_field_region_ocr_schema_requires_all_properties() -> None:
    assert _FIELD_REGION_OCR_JSON_SCHEMA["required"] == ["text", "confidence", "rationale"]


def test_field_referee_schema_requires_all_properties_and_keeps_nullable_ids() -> None:
    assert _FIELD_REFEREE_JSON_SCHEMA["required"] == [
        "finalText",
        "confidence",
        "rationale",
        "selectedCandidateId",
        "selectedProviderName",
        "disagreeingProviders",
    ]
    assert _FIELD_REFEREE_JSON_SCHEMA["properties"]["selectedCandidateId"] == {
        "anyOf": [
            {"type": "string"},
            {"type": "null"},
        ]
    }
    assert _FIELD_REFEREE_JSON_SCHEMA["properties"]["selectedProviderName"] == {
        "anyOf": [
            {"type": "string"},
            {"type": "null"},
        ]
    }
