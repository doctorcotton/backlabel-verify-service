from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable


class InMemoryJobDispatcher:
    # 用进程内调度模拟异步执行，但边界已经收敛为独立 dispatcher 端口。
    def __init__(self) -> None:
        self._handler: Callable[[str], Awaitable[None]] | None = None

    def bind_handler(self, handler: Callable[[str], Awaitable[None]]) -> None:
        self._handler = handler

    async def dispatch(self, task_id: str) -> None:
        if self._handler is None:
            raise RuntimeError("job dispatcher handler is not configured")
        asyncio.create_task(self._handler(task_id))
