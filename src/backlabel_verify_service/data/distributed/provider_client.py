from __future__ import annotations

import asyncio
from uuid import uuid4

from backlabel_verify_service.application.models import (
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.data.distributed.redis_coordination import (
    RedisProviderLease,
)


class DistributedProviderLeaseClient:
    """在 provider 本地保护之外增加跨 Pod 租约。"""

    def __init__(
        self,
        inner: VisionModelClient,
        lease: RedisProviderLease,
        *,
        acquire_timeout_seconds: float = 5.0,
        lease_seconds: int = 180,
        lease_renew_interval_seconds: float | None = None,
    ) -> None:
        self.inner = inner
        self.provider_name = inner.provider_name
        self._lease = lease
        self._acquire_timeout_seconds = acquire_timeout_seconds
        self._lease_seconds = lease_seconds
        self._lease_renew_interval_seconds = lease_renew_interval_seconds
        for attribute in (
            "tier",
            "priority",
            "max_concurrency",
            "max_image_side",
            "supports_image_detail",
            "structured_output_mode",
        ):
            if hasattr(inner, attribute):
                setattr(self, attribute, getattr(inner, attribute))

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse:
        holder = f"{self.provider_name}:{uuid4().hex}"
        deadline = asyncio.get_running_loop().time() + self._acquire_timeout_seconds
        while not await self._lease.acquire(
            self.provider_name,
            holder,
            ttl_seconds=self._lease_seconds,
        ):
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"provider {self.provider_name} 分布式并发槽位获取超时")
            await asyncio.sleep(0.1)
        heartbeat_stop = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._renew_lease(holder, heartbeat_stop),
            name=f"provider-lease-{holder}",
        )
        request_task = asyncio.create_task(
            self.inner.generate_json(request),
            name=f"provider-request-{holder}",
        )
        try:
            done, _pending = await asyncio.wait(
                {request_task, heartbeat},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if heartbeat in done and not heartbeat.result() and not request_task.done():
                request_task.cancel()
                await asyncio.gather(request_task, return_exceptions=True)
                raise RuntimeError(f"provider {self.provider_name} 分布式租约已丢失")
            return await request_task
        finally:
            if not request_task.done():
                request_task.cancel()
                await asyncio.gather(request_task, return_exceptions=True)
            heartbeat_stop.set()
            await heartbeat
            await self._lease.release(self.provider_name, holder)

    async def _renew_lease(self, holder: str, stopping: asyncio.Event) -> bool:
        interval = self._lease_renew_interval_seconds or max(1.0, self._lease_seconds / 3)
        while not stopping.is_set():
            try:
                await asyncio.wait_for(stopping.wait(), timeout=interval)
            except TimeoutError:
                try:
                    renewed = await self._lease.acquire(
                        self.provider_name,
                        holder,
                        ttl_seconds=self._lease_seconds,
                    )
                except Exception:
                    return False
                if not renewed:
                    return False
        return True
