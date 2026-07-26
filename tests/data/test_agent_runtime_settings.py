from __future__ import annotations

import pytest

from backlabel_verify_service.data.agent_runtime_settings import (
    load_agent_runtime_settings,
)


def test_named_agent_profile_resolves_all_roles_from_shared_defaults(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_ACTIVE_PROFILE", "jojo")
    monkeypatch.setenv("AGENT_PROFILE_JOJO_BASE_URL", "https://max.jojocode.com/v1")
    monkeypatch.setenv("AGENT_PROFILE_JOJO_API_KEY", "secret")
    monkeypatch.setenv("AGENT_PROFILE_JOJO_MODEL", "gpt-5.6-terra")
    monkeypatch.setenv("AGENT_PROFILE_JOJO_OCR_MAX_CONCURRENCY", "3")

    settings = load_agent_runtime_settings()

    assert settings.active_profile == "jojo"
    assert settings.manager.model == "gpt-5.6-terra"
    assert settings.locator.base_url == "https://max.jojocode.com/v1"
    assert settings.referee.api_key == "secret"
    assert settings.ocr_providers[0].max_concurrency == 3


def test_named_agent_profile_fails_fast_when_secret_is_missing(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_ACTIVE_PROFILE", "jojo")
    monkeypatch.setenv("AGENT_PROFILE_JOJO_BASE_URL", "https://max.jojocode.com/v1")
    monkeypatch.delenv("AGENT_PROFILE_JOJO_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="AGENT_PROFILE_JOJO_API_KEY"):
        load_agent_runtime_settings()


def test_legacy_agent_settings_keep_existing_environment_contract(monkeypatch) -> None:
    monkeypatch.delenv("AGENT_ACTIVE_PROFILE", raising=False)
    monkeypatch.setenv("AGENT_MANAGER_API_KEY", "legacy-secret")
    monkeypatch.setenv("AGENT_MANAGER_BASE_URL", "https://legacy.example/v1")
    monkeypatch.setenv("AGENT_MANAGER_MODEL", "legacy-model")
    monkeypatch.delenv("AGENT_LOCATOR_MODEL", raising=False)
    monkeypatch.delenv("AGENT_REFEREE_MODEL", raising=False)
    monkeypatch.delenv("AGENT_OCR_PROVIDER_SPECS", raising=False)

    settings = load_agent_runtime_settings()

    assert settings.legacy_fallback is True
    assert settings.manager.model == "legacy-model"
    assert settings.locator.model == "legacy-model"
    assert settings.ocr_providers[0].api_key == "legacy-secret"
