from __future__ import annotations

import asyncio
from time import perf_counter
from uuid import uuid4

from backlabel_verify_service.data.distributed.redis_coordination import (
    RedisProviderLease,
)


class RedisPiModelTurnLease:
    """Pi 管理模型每个 turn 都通过 Python Host 获取跨 Pod 租约。"""

    def __init__(
        self,
        lease: RedisProviderLease,
        *,
        provider_name: str = "pi-agent-manager",
        acquire_timeout_seconds: float = 5.0,
        lease_seconds: int = 180,
    ) -> None:
        self._lease = lease
        self._provider_name = provider_name
        self._acquire_timeout_seconds = acquire_timeout_seconds
        self._lease_seconds = lease_seconds
        self._holders: dict[tuple[str, str], str] = {}

    async def acquire(self, run_id: str, turn_id: str) -> float:
        key = (run_id, turn_id)
        if key in self._holders:
            return 0.0
        holder = f"{self._provider_name}:{run_id}:{turn_id}:{uuid4().hex}"
        started_at = perf_counter()
        deadline = (
            asyncio.get_running_loop().time() + self._acquire_timeout_seconds
        )
        while not await self._lease.acquire(
            self._provider_name,
            holder,
            ttl_seconds=self._lease_seconds,
        ):
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Pi 管理模型全局 provider lease 获取超时")
            await asyncio.sleep(0.1)
        self._holders[key] = holder
        return (perf_counter() - started_at) * 1000

    async def release(self, run_id: str, turn_id: str) -> None:
        holder = self._holders.pop((run_id, turn_id), None)
        if holder is not None:
            await self._lease.release(self._provider_name, holder)

    async def release_run(self, run_id: str) -> None:
        keys = [item for item in self._holders if item[0] == run_id]
        for _, turn_id in keys:
            await self.release(run_id, turn_id)
