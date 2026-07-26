from __future__ import annotations

import pytest

from backlabel_verify_service.data.runtime_settings import load_runtime_settings


def test_runtime_settings_default_to_memory(monkeypatch) -> None:
    monkeypatch.delenv("BACKLABEL_RUNTIME_MODE", raising=False)

    settings = load_runtime_settings()

    assert settings.mode == "memory"
    assert settings.database is None
    assert settings.object_store is None


def test_distributed_runtime_fails_fast_when_postgresql_is_missing(monkeypatch) -> None:
    monkeypatch.setenv("BACKLABEL_RUNTIME_MODE", "distributed")
    monkeypatch.delenv("BACKLABEL_DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="BACKLABEL_DATABASE_URL"):
        load_runtime_settings()


def test_distributed_runtime_requires_oss_and_parses_provider_limits(monkeypatch) -> None:
    values = {
        "BACKLABEL_RUNTIME_MODE": "distributed",
        "BACKLABEL_DATABASE_URL": "postgresql://user:pass@db/backlabel",
        "BACKLABEL_REDIS_URL": "redis://redis:6379/0",
        "BACKLABEL_OSS_ENDPOINT": "https://oss.example.com",
        "BACKLABEL_OSS_BUCKET": "backlabel",
        "BACKLABEL_OSS_ACCESS_KEY_ID": "key-id",
        "BACKLABEL_OSS_ACCESS_KEY_SECRET": "secret",
        "BACKLABEL_PROVIDER_CONCURRENCY_LIMITS": '{"jojo-ocr":3}',
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    settings = load_runtime_settings()

    assert settings.database is not None
    assert settings.database.url.startswith("postgresql+asyncpg://")
    assert settings.redis is not None
    assert settings.redis.provider_limits == {"jojo-ocr": 3}
    assert settings.object_store is not None
    assert settings.object_store.backend == "oss"
