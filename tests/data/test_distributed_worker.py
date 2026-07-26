from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backlabel_verify_service.application.models import (
    TaskStatus,
    VerificationTask,
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.data.distributed.provider_client import (
    DistributedProviderLeaseClient,
)
from backlabel_verify_service.data.distributed.worker import (
    BacklabelWorker,
    QueueMessage,
)
from backlabel_verify_service.data.runtime_settings import RedisSettings
from backlabel_verify_service.domain.models import PipelineProfile


class _FakeRedis:
    def __init__(self) -> None:
        self.acked: list[str] = []

    async def xack(self, _stream: str, _group: str, message_id: str) -> None:
        self.acked.append(message_id)


class _FakeGate:
    def __init__(self, *, start_results: list[bool], renew_result: bool = True) -> None:
        self.start_results = iter(start_results)
        self.start_calls = 0
        self.renew_result = renew_result
        self.finished: list[str] = []

    async def start(self, _task_id: str) -> bool:
        self.start_calls += 1
        return next(self.start_results, True)

    async def renew(self, _task_id: str) -> bool:
        return self.renew_result

    async def finish(self, task_id: str) -> None:
        self.finished.append(task_id)


class _FakeTaskRepository:
    def __init__(self, *, renew_result: bool = True, release_result: bool = True) -> None:
        self.renew_result = renew_result
        self.release_result = release_result
        self.released: list[str] = []

    async def renew_lease(self, _task_id: str) -> bool:
        return self.renew_result

    async def release_lease(self, task_id: str) -> bool:
        self.released.append(task_id)
        return self.release_result

    async def retry_count(self, _task_id: str) -> int:
        return 0


class _FakeService:
    def __init__(self, task: VerificationTask, *, block: bool = False) -> None:
        self.task = task
        self.block = block
        self.cancelled = False

    async def run_task(self, _task_id: str) -> None:
        if not self.block:
            return
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def get_task(self, _task_id: str) -> VerificationTask:
        return self.task


def _task() -> VerificationTask:
    return VerificationTask(
        task_id="task-worker",
        trace_id="trace-worker",
        document_id="document-worker",
        pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        filename="label.png",
        content_type="image/png",
        template_id=None,
        debug=False,
        status=TaskStatus.SUCCEEDED,
    )


def _worker(
    *,
    gate: _FakeGate,
    repository: _FakeTaskRepository,
    service: _FakeService,
    heartbeat_seconds: int = 30,
) -> tuple[BacklabelWorker, _FakeRedis]:
    redis = _FakeRedis()
    resources = SimpleNamespace(
        settings=SimpleNamespace(
            redis=RedisSettings(
                url="redis://test",
                heartbeat_seconds=heartbeat_seconds,
            )
        ),
        session_factory=None,
        redis=redis,
        gate=gate,
        task_repository=repository,
        service=service,
    )
    return BacklabelWorker(resources, worker_id="worker-test"), redis


async def test_worker_waits_for_global_running_slot_before_processing() -> None:
    task = _task()
    gate = _FakeGate(start_results=[False, True])
    worker, redis = _worker(
        gate=gate,
        repository=_FakeTaskRepository(),
        service=_FakeService(task),
    )

    await worker._handle_message(QueueMessage("1-0", task.task_id, task.trace_id, ""))

    assert gate.start_calls == 2
    assert redis.acked == ["1-0"]
    assert gate.finished == [task.task_id]


async def test_worker_cancels_execution_and_requeues_when_lease_is_lost() -> None:
    task = _task()
    service = _FakeService(task, block=True)
    gate = _FakeGate(start_results=[True], renew_result=True)
    repository = _FakeTaskRepository(renew_result=False, release_result=True)
    worker, redis = _worker(
        gate=gate,
        repository=repository,
        service=service,
        heartbeat_seconds=0,
    )

    with pytest.raises(RuntimeError, match="lease 续租失败"):
        await worker._handle_message(QueueMessage("2-0", task.task_id, task.trace_id, ""))

    assert service.cancelled
    assert repository.released == [task.task_id]
    assert redis.acked == ["2-0"]


class _BlockingVisionClient:
    provider_name = "provider-test"

    def __init__(self) -> None:
        self.cancelled = False

    async def generate_json(self, _request: VisionModelRequest) -> VisionModelResponse:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("不可达")


class _ExpiringProviderLease:
    def __init__(self) -> None:
        self.acquire_calls = 0
        self.released = False

    async def acquire(self, _provider: str, _holder: str, *, ttl_seconds: int) -> bool:
        del ttl_seconds
        self.acquire_calls += 1
        return self.acquire_calls == 1

    async def release(self, _provider: str, _holder: str) -> None:
        self.released = True


async def test_provider_request_is_cancelled_after_distributed_lease_loss() -> None:
    inner = _BlockingVisionClient()
    lease = _ExpiringProviderLease()
    client = DistributedProviderLeaseClient(
        inner,
        lease,
        lease_renew_interval_seconds=0.01,
    )
    request = VisionModelRequest(
        system_prompt="system",
        user_prompt="user",
        image_bytes=b"image",
        image_mime_type="image/png",
        json_schema_name="test",
        json_schema={"type": "object"},
    )

    with pytest.raises(RuntimeError, match="分布式租约已丢失"):
        await client.generate_json(request)

    assert inner.cancelled
    assert lease.released
