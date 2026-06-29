from __future__ import annotations

import pytest

from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    is_langsmith_enabled,
    sanitize_vision_inputs,
    traceable_stage,
)


def test_is_langsmith_enabled_false_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert is_langsmith_enabled() is False


def test_is_langsmith_enabled_true_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    assert is_langsmith_enabled() is True


def test_sanitize_vision_inputs_replaces_bytes() -> None:
    sanitized = sanitize_vision_inputs(
        {
            "image_bytes": b"png-bytes",
            "api_key": "secret",
            "field_key": "ingredients",
        }
    )
    assert sanitized == {
        "image_bytes": {"byteLength": 9, "kind": "bytes"},
        "api_key": "***",
        "field_key": "ingredients",
    }


@pytest.mark.asyncio
async def test_traceable_stage_noop_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    calls = 0

    @traceable_stage("demo_stage", run_type="tool")
    async def demo(value: int) -> int:
        nonlocal calls
        calls += 1
        return value + 1

    assert await demo(1) == 2
    assert calls == 1


def test_bind_run_metadata_noop_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    bind_run_metadata(trace_id="trace-1", field_key="ingredients")
