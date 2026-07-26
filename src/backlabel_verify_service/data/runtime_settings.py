from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class DatabaseSettings:
    url: str
    pool_size: int = 10
    max_overflow: int = 20


@dataclass(slots=True, frozen=True)
class RedisSettings:
    url: str
    stream: str = "backlabel:tasks"
    consumer_group: str = "backlabel-workers"
    max_running: int = 8
    max_pending: int = 64
    lease_seconds: int = 180
    heartbeat_seconds: int = 30
    worker_concurrency: int = 2
    provider_limits: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ObjectStoreSettings:
    backend: str
    endpoint_url: str
    bucket: str
    access_key_id: str
    secret_access_key: str
    security_token: str | None
    region: str
    key_prefix: str
    addressing_style: str = "virtual"


@dataclass(slots=True, frozen=True)
class RuntimeSettings:
    mode: str
    environment: str
    database: DatabaseSettings | None = None
    redis: RedisSettings | None = None
    object_store: ObjectStoreSettings | None = None

    @property
    def distributed(self) -> bool:
        return self.mode == "distributed"


def load_runtime_settings() -> RuntimeSettings:
    mode = _read("BACKLABEL_RUNTIME_MODE") or "memory"
    if mode not in {"memory", "distributed"}:
        raise RuntimeError("BACKLABEL_RUNTIME_MODE 必须是 memory 或 distributed")
    environment = _read("BACKLABEL_ENVIRONMENT") or "local"
    if mode == "memory":
        return RuntimeSettings(mode=mode, environment=environment)

    database_url = _required("BACKLABEL_DATABASE_URL")
    if database_url.startswith("postgres://"):
        database_url = "postgresql+asyncpg://" + database_url.removeprefix("postgres://")
    elif database_url.startswith("postgresql://"):
        database_url = "postgresql+asyncpg://" + database_url.removeprefix("postgresql://")

    backend = (_read("BACKLABEL_ARTIFACT_BACKEND") or "oss").lower()
    if backend not in {"oss", "minio"}:
        raise RuntimeError("BACKLABEL_ARTIFACT_BACKEND 必须是 oss 或 minio")
    object_store = ObjectStoreSettings(
        backend=backend,
        endpoint_url=_required("BACKLABEL_OSS_ENDPOINT"),
        bucket=_required("BACKLABEL_OSS_BUCKET"),
        access_key_id=_required("BACKLABEL_OSS_ACCESS_KEY_ID"),
        secret_access_key=_required("BACKLABEL_OSS_ACCESS_KEY_SECRET"),
        security_token=_read("BACKLABEL_OSS_SECURITY_TOKEN") or None,
        region=_read("BACKLABEL_OSS_REGION") or "auto",
        key_prefix=_read("BACKLABEL_OSS_KEY_PREFIX") or environment,
        addressing_style=(
            _read("BACKLABEL_OSS_ADDRESSING_STYLE")
            or ("path" if backend == "minio" else "virtual")
        ),
    )
    return RuntimeSettings(
        mode=mode,
        environment=environment,
        database=DatabaseSettings(
            url=database_url,
            pool_size=_positive_int("BACKLABEL_DATABASE_POOL_SIZE", 10),
            max_overflow=_non_negative_int("BACKLABEL_DATABASE_MAX_OVERFLOW", 20),
        ),
        redis=RedisSettings(
            url=_required("BACKLABEL_REDIS_URL"),
            stream=_read("BACKLABEL_REDIS_TASK_STREAM") or "backlabel:tasks",
            consumer_group=_read("BACKLABEL_REDIS_CONSUMER_GROUP") or "backlabel-workers",
            max_running=_positive_int("BACKLABEL_MAX_CONCURRENT_TASKS", 8),
            max_pending=_positive_int("BACKLABEL_MAX_PENDING_TASKS", 64),
            lease_seconds=_positive_int("BACKLABEL_TASK_LEASE_SECONDS", 180),
            heartbeat_seconds=_positive_int("BACKLABEL_TASK_HEARTBEAT_SECONDS", 30),
            worker_concurrency=_positive_int("BACKLABEL_WORKER_CONCURRENCY", 2),
            provider_limits=_provider_limits(),
        ),
        object_store=object_store,
    )


def _provider_limits() -> dict[str, int]:
    raw = _read("BACKLABEL_PROVIDER_CONCURRENCY_LIMITS")
    if not raw:
        return {}
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise RuntimeError("BACKLABEL_PROVIDER_CONCURRENCY_LIMITS 必须是 JSON 对象")
    limits = {str(name): int(value) for name, value in payload.items()}
    if any(limit <= 0 for limit in limits.values()):
        raise RuntimeError("provider 并发上限必须为正数")
    return limits


def _read(name: str) -> str:
    return os.getenv(name, "").strip()


def _required(name: str) -> str:
    value = _read(name)
    if not value:
        raise RuntimeError(f"distributed 模式缺少必需配置 {name}")
    return value


def _positive_int(name: str, default: int) -> int:
    raw = _read(name)
    value = default if not raw else int(raw)
    if value <= 0:
        raise RuntimeError(f"{name} 必须为正数")
    return value


def _non_negative_int(name: str, default: int) -> int:
    raw = _read(name)
    value = default if not raw else int(raw)
    if value < 0:
        raise RuntimeError(f"{name} 不能小于 0")
    return value
