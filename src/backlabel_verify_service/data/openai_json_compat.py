from __future__ import annotations

import re
from copy import deepcopy

_DASHSCOPE_JSON_HINT = "请以 JSON 格式输出。"
_JSON_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def is_dashscope_base_url(base_url: str) -> bool:
    return "dashscope.aliyuncs.com" in base_url


def strip_json_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _JSON_FENCE_PATTERN.sub("", stripped).strip()
    return stripped


def build_strict_json_schema(
    *,
    properties: dict[str, object],
    required: list[str] | tuple[str, ...],
    nullable_optional_fields: list[str] | tuple[str, ...] = (),
) -> dict[str, object]:
    """构造兼容 strict json_schema 的对象合同。"""

    required_names = set(required)
    nullable_optional_names = set(nullable_optional_fields)
    unknown_nullable_names = nullable_optional_names - set(properties)
    if unknown_nullable_names:
        raise ValueError(f"nullable_optional_fields 包含未声明字段: {sorted(unknown_nullable_names)}")

    normalized_properties: dict[str, object] = {}
    for field_name, field_schema in properties.items():
        schema_copy = deepcopy(field_schema)
        if field_name in nullable_optional_names and field_name not in required_names:
            schema_copy = {
                "anyOf": [
                    schema_copy,
                    {"type": "null"},
                ]
            }
        normalized_properties[field_name] = schema_copy

    return {
        "type": "object",
        "properties": normalized_properties,
        "required": list(normalized_properties.keys()),
        "additionalProperties": False,
    }


def ensure_json_prompt_for_dashscope(
    *,
    base_url: str,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, str]:
    if not is_dashscope_base_url(base_url):
        return system_prompt, user_prompt
    combined = f"{system_prompt}\n{user_prompt}"
    if "json" in combined.lower():
        return system_prompt, user_prompt
    if system_prompt.strip():
        return f"{system_prompt.rstrip()}\n{_DASHSCOPE_JSON_HINT}", user_prompt
    if user_prompt.strip():
        return system_prompt, f"{user_prompt.rstrip()}\n{_DASHSCOPE_JSON_HINT}"
    return _DASHSCOPE_JSON_HINT, user_prompt
