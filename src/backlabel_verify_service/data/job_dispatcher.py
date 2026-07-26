from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from backlabel_verify_service.application.ports import JobQueueSaturatedError


class InMemoryJobDispatcher:
    """进程内有界调度器；运行槽位和等待队列分别设上限。"""

    def __init__(self, *, max_concurrent_tasks: int = 2, max_pending_tasks: int = 16) -> None:
        if max_concurrent_tasks <= 0 or max_pending_tasks <= 0:
            raise ValueError("任务并发数和等待数必须为正数")
        self._handler: Callable[[str], Awaitable[None]] | None = None
        self._max_concurrent_tasks = max_concurrent_tasks
        self._semaphore = asyncio.Semaphore(max_concurrent_tasks)
        self._max_pending_tasks = max_pending_tasks
        self._scheduled: set[asyncio.Task[None]] = set()
        self._running_count = 0
        self._state_lock = asyncio.Lock()
        self.rejected_count = 0

    @property
    def queue_depth(self) -> int:
        return max(0, len(self._scheduled) - self._running_count)

    @property
    def running_count(self) -> int:
        return self._running_count

    def bind_handler(self, handler: Callable[[str], Awaitable[None]]) -> None:
        self._handler = handler

    async def dispatch(self, task_id: str) -> None:
        if self._handler is None:
            raise RuntimeError("job dispatcher handler is not configured")
        async with self._state_lock:
            if len(self._scheduled) >= self._max_concurrent_tasks + self._max_pending_tasks:
                self.rejected_count += 1
                raise JobQueueSaturatedError("task_queue_saturated")
            task = asyncio.create_task(self._run(task_id))
            self._scheduled.add(task)
            task.add_done_callback(self._on_done)

    def _on_done(self, task: asyncio.Task[None]) -> None:
        self._scheduled.discard(task)
        if not task.cancelled():
            # 主任务状态由 use case 持久化；这里消费异常，避免事件循环重复告警。
            task.exception()

    async def _run(self, task_id: str) -> None:
        async with self._semaphore:
            async with self._state_lock:
                self._running_count += 1
            try:
                assert self._handler is not None
                await self._handler(task_id)
            finally:
                async with self._state_lock:
                    self._running_count -= 1
