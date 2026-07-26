from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from redis.exceptions import ResponseError

from backlabel_verify_service.application.models import TaskStatus
from backlabel_verify_service.bootstrap.distributed_runtime import (
    DistributedRuntimeResources,
)
from backlabel_verify_service.data.distributed.outbox_relay import (
    RedisStreamOutboxRelay,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class QueueMessage:
    message_id: str
    task_id: str
    trace_id: str
    traceparent: str


class BacklabelWorker:
    def __init__(self, resources: DistributedRuntimeResources, *, worker_id: str) -> None:
        self._resources = resources
        self._worker_id = worker_id
        self._settings = resources.settings.redis
        if self._settings is None:
            raise RuntimeError("Worker 缺少 Redis 配置")
        self._stopping = asyncio.Event()
        self._active_task_ids: set[str] = set()
        self._relay = RedisStreamOutboxRelay(
            resources.session_factory,
            resources.redis,
            self._settings,
            resources.gate,
        )

    async def run(self) -> None:
        await self._ensure_consumer_group()
        relay_task = asyncio.create_task(self._relay.run(), name="outbox-relay")
        consumers = [
            asyncio.create_task(self._consume(index), name=f"worker-consumer-{index}")
            for index in range(self._settings.worker_concurrency)
        ]
        await self._stopping.wait()
        self._relay.stop()
        await asyncio.gather(*consumers, return_exceptions=True)
        await relay_task

    def stop(self) -> None:
        self._stopping.set()

    async def _ensure_consumer_group(self) -> None:
        try:
            await self._resources.redis.xgroup_create(
                self._settings.stream,
                self._settings.consumer_group,
                id="0-0",
                mkstream=True,
            )
        except ResponseError as error:
            if "BUSYGROUP" not in str(error):
                raise

    async def _consume(self, index: int) -> None:
        consumer = f"{self._worker_id}-{index}"
        while not self._stopping.is_set():
            message = await self._read_message(consumer)
            if message is None:
                continue
            try:
                await self._handle_message(message)
            except Exception:
                logger.exception(
                    "worker 消费任务失败",
                    extra={"task_id": message.task_id, "worker_id": self._worker_id},
                )
                await asyncio.sleep(1)

    async def _read_message(self, consumer: str) -> QueueMessage | None:
        response = await self._resources.redis.xreadgroup(
            self._settings.consumer_group,
            consumer,
            {self._settings.stream: ">"},
            count=1,
            block=1000,
        )
        if not response:
            claimed = await self._resources.redis.xautoclaim(
                self._settings.stream,
                self._settings.consumer_group,
                consumer,
                min_idle_time=self._settings.lease_seconds * 1000,
                start_id="0-0",
                count=1,
            )
            messages = claimed[1] if len(claimed) > 1 else []
            if not messages:
                return None
            message_id, fields = messages[0]
        else:
            _stream, messages = response[0]
            message_id, fields = messages[0]
        return QueueMessage(
            message_id=str(message_id),
            task_id=str(fields["task_id"]),
            trace_id=str(fields["trace_id"]),
            traceparent=str(fields.get("traceparent") or ""),
        )

    async def _handle_message(self, message: QueueMessage) -> None:
        if not await self._wait_for_admission(message.task_id):
            return
        self._active_task_ids.add(message.task_id)
        heartbeat_stop = asyncio.Event()
        heartbeat_lost = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._heartbeat(message.task_id, heartbeat_stop, heartbeat_lost),
            name=f"lease-heartbeat-{message.task_id}",
        )
        execution = asyncio.create_task(
            self._resources.service.run_task(message.task_id),
            name=f"task-execution-{message.task_id}",
        )
        lease_guard = asyncio.create_task(
            heartbeat_lost.wait(),
            name=f"lease-guard-{message.task_id}",
        )
        try:
            done, _pending = await asyncio.wait(
                {execution, lease_guard},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lease_guard in done and heartbeat_lost.is_set() and not execution.done():
                execution.cancel()
                await asyncio.gather(execution, return_exceptions=True)
                if await self._resources.task_repository.release_lease(message.task_id):
                    await self._ack_and_finish(message)
                raise RuntimeError(f"任务 {message.task_id} lease 续租失败，已停止当前执行")
            await execution
            task = await self._resources.service.get_task(message.task_id)
            if task is None:
                await self._ack_and_finish(message)
                return
            if task.status == TaskStatus.FAILED and task.error is not None and task.error.retryable:
                retry_count = await self._resources.task_repository.retry_count(message.task_id)
                if retry_count < 2:
                    delay = (5, 30)[retry_count]
                    await self._resources.task_repository.requeue_retry(
                        task,
                        delay_seconds=delay,
                    )
            if task.status in {TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.QUEUED}:
                await self._ack_and_finish(message)
        except asyncio.CancelledError:
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)
            await self._resources.task_repository.release_lease(message.task_id)
            await self._resources.gate.finish(message.task_id)
            raise
        finally:
            lease_guard.cancel()
            await asyncio.gather(lease_guard, return_exceptions=True)
            heartbeat_stop.set()
            await heartbeat
            self._active_task_ids.discard(message.task_id)

    async def _wait_for_admission(self, task_id: str) -> bool:
        while not self._stopping.is_set():
            if await self._resources.gate.start(task_id):
                return True
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=0.1)
            except TimeoutError:
                pass
        return False

    async def _heartbeat(
        self,
        task_id: str,
        stopping: asyncio.Event,
        lease_lost: asyncio.Event,
    ) -> None:
        while not stopping.is_set():
            try:
                await asyncio.wait_for(
                    stopping.wait(),
                    timeout=self._settings.heartbeat_seconds,
                )
            except TimeoutError:
                try:
                    database_ok, redis_ok = await asyncio.gather(
                        self._resources.task_repository.renew_lease(task_id),
                        self._resources.gate.renew(task_id),
                    )
                except Exception:
                    logger.exception(
                        "worker lease 续租异常",
                        extra={"task_id": task_id, "worker_id": self._worker_id},
                    )
                    lease_lost.set()
                    return
                if not database_ok or not redis_ok:
                    logger.warning(
                        "worker lease 续租失败",
                        extra={"task_id": task_id, "worker_id": self._worker_id},
                    )
                    lease_lost.set()
                    return

    async def _ack_and_finish(self, message: QueueMessage) -> None:
        await self._resources.gate.finish(message.task_id)
        await self._resources.redis.xack(
            self._settings.stream,
            self._settings.consumer_group,
            message.message_id,
        )
