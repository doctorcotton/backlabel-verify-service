from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from socket import gethostname
from uuid import uuid4

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.bootstrap.default_service_factory import (
    build_default_verify_use_case,
)
from backlabel_verify_service.data.agent_provider_registry import (
    AgentOcrProviderRegistry,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentRuntimeSettings,
    load_agent_runtime_settings,
)
from backlabel_verify_service.data.distributed.artifact_store import (
    OssArtifactContentStore,
    PostgresArtifactIndexRepository,
)
from backlabel_verify_service.data.distributed.database import create_database
from backlabel_verify_service.data.distributed.pi_model_turn_lease import (
    RedisPiModelTurnLease,
)
from backlabel_verify_service.data.distributed.provider_client import (
    DistributedProviderLeaseClient,
)
from backlabel_verify_service.data.distributed.redis_coordination import (
    DistributedJobDispatcher,
    RedisAdmissionGate,
    RedisProviderLease,
)
from backlabel_verify_service.data.distributed.task_repository import (
    PostgresTaskRepository,
)
from backlabel_verify_service.data.pi_runtime_settings import (
    load_pi_runtime_settings,
    ping_pi_socket,
)
from backlabel_verify_service.data.runtime_settings import RuntimeSettings
from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


@dataclass(slots=True)
class DistributedRuntimeResources:
    settings: RuntimeSettings
    agent_settings: AgentRuntimeSettings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    task_repository: PostgresTaskRepository
    artifact_store: OssArtifactContentStore
    gate: RedisAdmissionGate
    service: VerificationApplicationService
    require_pi_sidecar: bool = False

    async def readiness(self) -> dict[str, str]:
        checks = {
            "postgresql": self.task_repository.ping(),
            "redis": self.gate.ping(),
            "oss": self.artifact_store.ping(),
        }
        pi_settings = load_pi_runtime_settings()
        if self.require_pi_sidecar and pi_settings.may_select_pi:
            checks["pi_sidecar"] = ping_pi_socket(pi_settings)
        outcomes = await asyncio.gather(*checks.values(), return_exceptions=True)
        return {
            name: "ok" if not isinstance(outcome, BaseException) else "failed"
            for name, outcome in zip(checks, outcomes, strict=True)
        }

    async def close(self) -> None:
        await self.artifact_store.close()
        await self.redis.aclose()
        await self.engine.dispose()


def build_distributed_runtime(
    settings: RuntimeSettings,
    *,
    worker_id: str | None = None,
) -> DistributedRuntimeResources:
    if not settings.distributed or not settings.database or not settings.redis or not settings.object_store:
        raise RuntimeError("distributed runtime 配置不完整")
    resolved_worker_id = worker_id or f"{gethostname()}-{uuid4().hex[:8]}"
    engine, session_factory = create_database(settings.database)
    redis = Redis.from_url(settings.redis.url, decode_responses=True)
    gate = RedisAdmissionGate(redis, settings.redis)
    provider_lease = RedisProviderLease(redis, settings.redis)
    pi_settings = load_pi_runtime_settings()
    pi_lease_settings = replace(
        settings.redis,
        provider_limits={
            **settings.redis.provider_limits,
            "pi-agent-manager": pi_settings.max_concurrent_runs,
        },
    )
    pi_model_turn_lease = RedisPiModelTurnLease(
        RedisProviderLease(redis, pi_lease_settings),
        lease_seconds=max(
            settings.redis.lease_seconds,
            pi_settings.run_timeout_seconds + 30,
        ),
    )
    agent_settings = load_agent_runtime_settings()
    base_clients = AgentOcrProviderRegistry(settings=agent_settings).list_clients()
    clients = [
        DistributedProviderLeaseClient(
            client,
            provider_lease,
            lease_seconds=settings.redis.lease_seconds,
        )
        for client in base_clients
    ]
    task_repository = PostgresTaskRepository(
        session_factory,
        lease_owner=resolved_worker_id,
        lease_seconds=settings.redis.lease_seconds,
    )
    artifact_store = OssArtifactContentStore(settings.object_store)
    use_case = build_default_verify_use_case(
        agent_runtime_settings=agent_settings,
        agent_ocr_clients=clients,
        task_repository=task_repository,
        artifact_index_repository=PostgresArtifactIndexRepository(session_factory),
        artifact_content_store=artifact_store,
        job_dispatcher=DistributedJobDispatcher(gate),
        telemetry_recorder=InMemoryTelemetryRecorder(),
        enable_agent_field_runtime=True,
        load_repo_agent_env=False,
        pi_model_turn_lease=pi_model_turn_lease,
    )
    return DistributedRuntimeResources(
        settings=settings,
        agent_settings=agent_settings,
        engine=engine,
        session_factory=session_factory,
        redis=redis,
        task_repository=task_repository,
        artifact_store=artifact_store,
        gate=gate,
        service=VerificationApplicationService(use_case=use_case),
        require_pi_sidecar=worker_id is not None,
    )
