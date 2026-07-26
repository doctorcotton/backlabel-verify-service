from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backlabel_verify_service.application.models import TaskStatus
from backlabel_verify_service.data.distributed.database import OutboxRow, TaskRow
from backlabel_verify_service.data.distributed.redis_coordination import (
    RedisAdmissionGate,
)
from backlabel_verify_service.data.runtime_settings import RedisSettings


class RedisStreamOutboxRelay:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        redis: Redis,
        redis_settings: RedisSettings,
        gate: RedisAdmissionGate,
    ) -> None:
        self._session_factory = session_factory
        self._redis = redis
        self._settings = redis_settings
        self._gate = gate
        self._stopping = asyncio.Event()

    async def relay_once(self, *, batch_size: int = 100) -> int:
        published = 0
        async with self._session_factory.begin() as session:
            result = await session.execute(
                select(OutboxRow)
                .join(TaskRow, TaskRow.task_id == OutboxRow.task_id)
                .where(
                    OutboxRow.published_at.is_(None),
                    OutboxRow.available_at <= datetime.now(tz=UTC),
                    TaskRow.status == TaskStatus.QUEUED.value,
                )
                .order_by(OutboxRow.id)
                .limit(batch_size)
                .with_for_update(skip_locked=True)
            )
            for row in result.scalars():
                if not await self._gate.reserve(row.task_id):
                    continue
                payload = dict(row.payload)
                await self._redis.xadd(
                    self._settings.stream,
                    {
                        "task_id": str(payload["task_id"]),
                        "trace_id": str(payload["trace_id"]),
                        "traceparent": str(payload["traceparent"]),
                        "outbox_id": str(row.id),
                    },
                )
                row.published_at = datetime.now(tz=UTC)
                published += 1
        return published

    async def run(self, *, poll_seconds: float = 0.5) -> None:
        while not self._stopping.is_set():
            published = await self.relay_once()
            if published == 0:
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=poll_seconds)
                except TimeoutError:
                    pass

    def stop(self) -> None:
        self._stopping.set()
