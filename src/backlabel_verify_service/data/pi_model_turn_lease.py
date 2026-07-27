from __future__ import annotations

import asyncio
from time import perf_counter


class LocalPiModelTurnLease:
    """本地模式也限制模型 turn，避免 Sidecar 绕过 Worker 的并发保护。"""

    def __init__(
        self,
        max_concurrency: int,
        *,
        acquire_timeout_seconds: float = 5.0,
    ) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._acquire_timeout_seconds = acquire_timeout_seconds
        self._holders: set[tuple[str, str]] = set()

    async def acquire(self, run_id: str, turn_id: str) -> float:
        key = (run_id, turn_id)
        if key in self._holders:
            return 0.0
        started_at = perf_counter()
        await asyncio.wait_for(
            self._semaphore.acquire(),
            timeout=self._acquire_timeout_seconds,
        )
        self._holders.add(key)
        return (perf_counter() - started_at) * 1000

    async def release(self, run_id: str, turn_id: str) -> None:
        key = (run_id, turn_id)
        if key not in self._holders:
            return
        self._holders.remove(key)
        self._semaphore.release()

    async def release_run(self, run_id: str) -> None:
        keys = [item for item in self._holders if item[0] == run_id]
        for _, turn_id in keys:
            await self.release(run_id, turn_id)
