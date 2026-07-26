from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import boto3
import httpx
import pytest
from redis.asyncio import Redis
from sqlalchemy import func, select, text, update

from backlabel_verify_service.application.models import TaskStatus, VerificationTask
from backlabel_verify_service.data.distributed.artifact_store import (
    OssArtifactContentStore,
    PostgresArtifactIndexRepository,
)
from backlabel_verify_service.data.distributed.database import (
    ArtifactRow,
    OutboxRow,
    TaskRow,
    create_database,
)
from backlabel_verify_service.data.distributed.outbox_relay import (
    RedisStreamOutboxRelay,
)
from backlabel_verify_service.data.distributed.redis_coordination import (
    RedisAdmissionGate,
)
from backlabel_verify_service.data.distributed.task_repository import (
    PostgresTaskRepository,
)
from backlabel_verify_service.data.runtime_settings import (
    DatabaseSettings,
    ObjectStoreSettings,
    RedisSettings,
)
from backlabel_verify_service.domain.models import ArtifactReference, PipelineProfile
from backlabel_verify_service.presentation.api import create_app

pytestmark = [
    pytest.mark.distributed_integration,
    pytest.mark.skipif(
        os.getenv("RUN_DISTRIBUTED_INTEGRATION") != "1",
        reason="需要本地 PostgreSQL、Redis 和 MinIO",
    ),
]

DATABASE_URL = os.getenv(
    "BACKLABEL_TEST_DATABASE_URL",
    "postgresql+asyncpg://backlabel:backlabel@127.0.0.1:55432/backlabel",
)
REDIS_URL = os.getenv("BACKLABEL_TEST_REDIS_URL", "redis://127.0.0.1:56379/15")


def _task(task_id: str = "task-integration") -> VerificationTask:
    return VerificationTask(
        task_id=task_id,
        trace_id="trace_0123456789abcdef0123456789abcdef",
        document_id="doc-1",
        pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        filename="label.png",
        content_type="image/png",
        template_id=None,
        debug=False,
        status=TaskStatus.PENDING,
    )


async def _resources():
    engine, session_factory = create_database(DatabaseSettings(url=DATABASE_URL))
    redis = Redis.from_url(REDIS_URL, decode_responses=True)
    async with session_factory.begin() as session:
        await session.execute(text("TRUNCATE task_outbox, artifact_index, verification_tasks RESTART IDENTITY CASCADE"))
    await redis.flushdb()
    return engine, session_factory, redis


async def test_transactional_outbox_is_idempotent_and_relayed_once() -> None:
    engine, session_factory, redis = await _resources()
    settings = RedisSettings(url=REDIS_URL, max_running=1, max_pending=2)
    gate = RedisAdmissionGate(redis, settings)
    repository = PostgresTaskRepository(session_factory, lease_owner="worker-a")
    try:
        task = _task()
        await repository.save_task(task)
        task.status = TaskStatus.QUEUED
        await repository.update_task(task)
        await repository.update_task(task)

        async with session_factory() as session:
            outbox_count = await session.scalar(select(func.count()).select_from(OutboxRow))
        assert outbox_count == 1

        relay = RedisStreamOutboxRelay(session_factory, redis, settings, gate)
        assert await relay.relay_once() == 1
        assert await relay.relay_once() == 0
        assert await redis.xlen(settings.stream) == 1
    finally:
        await redis.aclose()
        await engine.dispose()


async def test_terminal_task_discards_unpublished_outbox() -> None:
    engine, session_factory, redis = await _resources()
    settings = RedisSettings(url=REDIS_URL, max_running=1, max_pending=1)
    gate = RedisAdmissionGate(redis, settings)
    repository = PostgresTaskRepository(session_factory, lease_owner="worker-a")
    try:
        task = _task("task-rejected")
        await repository.save_task(task)
        task.status = TaskStatus.QUEUED
        await repository.update_task(task)
        task.status = TaskStatus.FAILED
        await repository.update_task(task)

        relay = RedisStreamOutboxRelay(session_factory, redis, settings, gate)
        assert await relay.relay_once() == 0
        assert await redis.xlen(settings.stream) == 0
        async with session_factory() as session:
            unpublished = await session.scalar(
                select(func.count())
                .select_from(OutboxRow)
                .where(OutboxRow.published_at.is_(None))
            )
        assert unpublished == 0
    finally:
        await redis.aclose()
        await engine.dispose()


async def test_expired_worker_lease_can_be_reclaimed_without_second_terminal_owner() -> None:
    engine, session_factory, redis = await _resources()
    first = PostgresTaskRepository(session_factory, lease_owner="worker-a", lease_seconds=180)
    second = PostgresTaskRepository(session_factory, lease_owner="worker-b", lease_seconds=180)
    try:
        task = _task("task-lease")
        await first.save_task(task)
        task.status = TaskStatus.QUEUED
        await first.update_task(task)
        claimed = await first.claim_task(
            task.task_id,
            from_statuses=(TaskStatus.QUEUED, TaskStatus.PENDING),
            started_at=datetime.now(tz=UTC),
        )
        assert claimed is not None
        assert await second.claim_task(
            task.task_id,
            from_statuses=(TaskStatus.QUEUED, TaskStatus.PENDING),
            started_at=datetime.now(tz=UTC),
        ) is None

        async with session_factory.begin() as session:
            await session.execute(
                update(TaskRow)
                .where(TaskRow.task_id == task.task_id)
                .values(lease_expires_at=datetime.now(tz=UTC) - timedelta(seconds=1))
            )
        reclaimed = await second.claim_task(
            task.task_id,
            from_statuses=(TaskStatus.QUEUED, TaskStatus.PENDING),
            started_at=datetime.now(tz=UTC),
        )
        assert reclaimed is not None
        assert reclaimed.status is TaskStatus.RUNNING
    finally:
        await redis.aclose()
        await engine.dispose()


async def test_redis_admission_enforces_global_running_and_pending_capacity() -> None:
    engine, _session_factory, redis = await _resources()
    gate = RedisAdmissionGate(
        redis,
        RedisSettings(url=REDIS_URL, max_running=1, max_pending=1),
    )
    try:
        assert await gate.reserve("task-1")
        assert await gate.reserve("task-2")
        assert not await gate.reserve("task-3")
        assert await gate.start("task-1")
        assert not await gate.start("task-2")
        await gate.finish("task-1")
        assert await gate.start("task-2")
    finally:
        await redis.aclose()
        await engine.dispose()


async def test_minio_content_and_postgresql_index_are_idempotent() -> None:
    engine, session_factory, redis = await _resources()
    object_settings = ObjectStoreSettings(
        backend="minio",
        endpoint_url="http://127.0.0.1:59000",
        bucket="backlabel-integration",
        access_key_id="backlabel",
        secret_access_key="backlabel-secret",
        security_token=None,
        region="us-east-1",
        key_prefix="integration",
        addressing_style="path",
    )
    client = boto3.client(
        "s3",
        endpoint_url=object_settings.endpoint_url,
        aws_access_key_id=object_settings.access_key_id,
        aws_secret_access_key=object_settings.secret_access_key,
        region_name=object_settings.region,
    )
    try:
        try:
            client.create_bucket(Bucket=object_settings.bucket)
        except client.exceptions.BucketAlreadyOwnedByYou:
            pass
        repository = PostgresTaskRepository(session_factory, lease_owner="worker-a")
        task = _task("task-artifact")
        await repository.save_task(task)
        store = OssArtifactContentStore(object_settings)
        pointer = await store.put_bytes(
            task_id=task.task_id,
            artifact_id="artifact-1",
            content=b"content",
            content_type="application/octet-stream",
        )
        duplicate = await store.put_bytes(
            task_id=task.task_id,
            artifact_id="artifact-1",
            content=b"content",
            content_type="application/octet-stream",
        )
        assert pointer.storage_key == duplicate.storage_key

        index = PostgresArtifactIndexRepository(session_factory)
        artifact = ArtifactReference(
            artifact_id="artifact-1",
            stage_name="stage",
            provider_name="provider",
            content_type="application/octet-stream",
            storage_uri=pointer.storage_uri,
            sha256=pointer.sha256,
            etag=pointer.etag,
            content_length=pointer.content_length,
        )
        await index.save_reference(task.task_id, artifact)
        await index.save_reference(task.task_id, artifact)
        async with session_factory() as session:
            count = await session.scalar(select(func.count()).select_from(ArtifactRow))
        assert count == 1
        assert await store.get_bytes_by_uri(pointer.storage_uri) == b"content"
        await store.close()
    finally:
        client.close()
        await redis.aclose()
        await engine.dispose()


async def test_distributed_api_readiness_and_global_overload_response(monkeypatch) -> None:
    engine, _session_factory, redis = await _resources()
    client = boto3.client(
        "s3",
        endpoint_url="http://127.0.0.1:59000",
        aws_access_key_id="backlabel",
        aws_secret_access_key="backlabel-secret",
        region_name="us-east-1",
    )
    try:
        try:
            client.create_bucket(Bucket="backlabel-api")
        except client.exceptions.BucketAlreadyOwnedByYou:
            pass
    finally:
        client.close()
        await redis.aclose()
        await engine.dispose()

    environment = {
        "BACKLABEL_RUNTIME_MODE": "distributed",
        "BACKLABEL_ENVIRONMENT": "integration",
        "BACKLABEL_DATABASE_URL": DATABASE_URL,
        "BACKLABEL_REDIS_URL": REDIS_URL,
        "BACKLABEL_MAX_CONCURRENT_TASKS": "1",
        "BACKLABEL_MAX_PENDING_TASKS": "1",
        "BACKLABEL_ARTIFACT_BACKEND": "minio",
        "BACKLABEL_OSS_ENDPOINT": "http://127.0.0.1:59000",
        "BACKLABEL_OSS_BUCKET": "backlabel-api",
        "BACKLABEL_OSS_ACCESS_KEY_ID": "backlabel",
        "BACKLABEL_OSS_ACCESS_KEY_SECRET": "backlabel-secret",
        "BACKLABEL_OSS_REGION": "us-east-1",
        "BACKLABEL_OSS_ADDRESSING_STYLE": "path",
        "AGENT_ACTIVE_PROFILE": "integration",
        "AGENT_PROFILE_INTEGRATION_BASE_URL": "https://provider.invalid/v1",
        "AGENT_PROFILE_INTEGRATION_API_KEY": "integration-secret",
        "AGENT_PROFILE_INTEGRATION_MODEL": "integration-model",
        "AGENT_PROFILE_INTEGRATION_API_MODE": "responses",
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    app = create_app()
    expected_fields = (
        '[{"fieldKey":"name","expectedText":"A",'
        '"comparisonRule":"verbatim_match","required":true}]'
    )
    image_bytes = (
        os.path.join("tests", "fixtures", "agent_vlm_verbatim", "samples", "typo_fail.png")
    )
    with open(image_bytes, "rb") as file:
        upload = file.read()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
            ready = await api.get("/ready")
            assert ready.status_code == 200
            assert ready.json()["checks"] == {
                "postgresql": "ok",
                "redis": "ok",
                "oss": "ok",
            }
            statuses = []
            for index in range(3):
                response = await api.post(
                    "/api/v1/agent-verifications",
                    files={"file": (f"label-{index}.png", upload, "image/png")},
                    data={"expectedFields": expected_fields},
                )
                statuses.append(response.status_code)
            assert statuses == [202, 202, 503]
