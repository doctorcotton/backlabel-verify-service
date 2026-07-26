from __future__ import annotations

from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
    AgentOcrProviderSettings,
    AgentRuntimeSettings,
)
from backlabel_verify_service.eval.preflight import preflight_passed, run_eval_preflight


def _settings() -> AgentRuntimeSettings:
    model = AgentModelSettings(
        api_key="secret",
        base_url="https://provider.example/v1",
        model="vision-model",
        api_mode="responses",
        timeout_seconds=10,
    )
    return AgentRuntimeSettings(
        active_profile="test",
        manager=model,
        locator=model,
        referee=model,
        ocr_providers=(
            AgentOcrProviderSettings(
                name="ocr",
                base_url=model.base_url,
                api_key=model.api_key,
                model=model.model,
                api_mode=model.api_mode,
            ),
        ),
    )


async def test_preflight_deduplicates_model_endpoints_and_runs_concrete_smoke() -> None:
    calls: list[tuple[str, str]] = []

    async def probe(provider: str, settings: AgentModelSettings) -> None:
        calls.append((provider, settings.model))

    checks = await run_eval_preflight(_settings(), probe=probe)

    assert preflight_passed(checks)
    assert [check.name for check in checks] == [
        "configuration",
        "concrete_runtime",
        "structured_vision",
    ]
    assert calls == [("manager", "vision-model")]


async def test_preflight_reports_remote_probe_failure_without_leaking_secret() -> None:
    async def probe(_provider: str, _settings: AgentModelSettings) -> None:
        raise RuntimeError("endpoint unavailable")

    checks = await run_eval_preflight(_settings(), probe=probe)

    assert not preflight_passed(checks)
    assert checks[-1].status == "failed"
    assert "secret" not in checks[-1].detail
