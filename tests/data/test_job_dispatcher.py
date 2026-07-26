from __future__ import annotations

import asyncio

import pytest

from backlabel_verify_service.application.ports import JobQueueSaturatedError
from backlabel_verify_service.data.job_dispatcher import InMemoryJobDispatcher


async def test_job_dispatcher_bounds_running_and_pending_tasks() -> None:
    dispatcher = InMemoryJobDispatcher(max_concurrent_tasks=1, max_pending_tasks=1)
    release = asyncio.Event()

    async def handler(_task_id: str) -> None:
        await release.wait()

    dispatcher.bind_handler(handler)
    await dispatcher.dispatch("task-1")
    await dispatcher.dispatch("task-2")

    with pytest.raises(JobQueueSaturatedError):
        await dispatcher.dispatch("task-3")

    assert dispatcher.rejected_count == 1
    release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
