from __future__ import annotations

import re

_DASHSCOPE_JSON_HINT = "请以 JSON 格式输出。"
_JSON_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def is_dashscope_base_url(base_url: str) -> bool:
    return "dashscope.aliyuncs.com" in base_url


def strip_json_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _JSON_FENCE_PATTERN.sub("", stripped).strip()
    return stripped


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
