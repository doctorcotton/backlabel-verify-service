from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backlabel_verify_service.application.models import TaskStatus, VerificationTask
from backlabel_verify_service.data.distributed.database import OutboxRow, TaskRow
from backlabel_verify_service.data.distributed.task_codec import (
    deserialize_task,
    serialize_task,
)


class PostgresTaskRepository:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        lease_owner: str,
        lease_seconds: int = 180,
    ) -> None:
        self._session_factory = session_factory
        self._lease_owner = lease_owner
        self._lease_seconds = lease_seconds

    async def save_task(self, task: VerificationTask) -> None:
        async with self._session_factory.begin() as session:
            session.add(
                TaskRow(
                    task_id=task.task_id,
                    trace_id=task.trace_id,
                    status=task.status.value,
                    version=0,
                    retry_count=0,
                    payload=serialize_task(task),
                    created_at=task.created_at,
                )
            )

    async def get_task(self, task_id: str) -> VerificationTask | None:
        async with self._session_factory() as session:
            row = await session.get(TaskRow, task_id)
            return deserialize_task(row.payload) if row is not None else None

    async def update_task(self, task: VerificationTask) -> None:
        async with self._session_factory.begin() as session:
            row = await self._locked_row(session, task.task_id)
            if row is None:
                raise RuntimeError(f"任务不存在: {task.task_id}")
            previous_status = row.status
            row.version += 1
            row.status = task.status.value
            row.payload = serialize_task(task)
            row.trace_id = task.trace_id
            if task.status in {TaskStatus.SUCCEEDED, TaskStatus.FAILED}:
                row.lease_owner = None
                row.lease_expires_at = None
                # 终态任务不能再由历史 outbox 重新进入队列。
                await session.execute(
                    update(OutboxRow)
                    .where(
                        OutboxRow.task_id == task.task_id,
                        OutboxRow.published_at.is_(None),
                    )
                    .values(published_at=datetime.now(tz=UTC))
                )
            if task.status == TaskStatus.QUEUED and previous_status != TaskStatus.QUEUED.value:
                self._append_outbox(session, row, available_at=row.available_at)

    async def claim_task(
        self,
        task_id: str,
        *,
        from_statuses: tuple[TaskStatus, ...],
        started_at: datetime,
    ) -> VerificationTask | None:
        now = datetime.now(tz=UTC)
        async with self._session_factory.begin() as session:
            row = await self._locked_row(session, task_id)
            if row is None or (row.available_at is not None and row.available_at > now):
                return None
            allowed = row.status in {status.value for status in from_statuses}
            expired_running = (
                row.status == TaskStatus.RUNNING.value
                and row.lease_expires_at is not None
                and row.lease_expires_at <= now
            )
            if not allowed and not expired_running:
                return None
            task = deserialize_task(row.payload)
            task.status = TaskStatus.RUNNING
            task.started_at = started_at
            task.finished_at = None
            row.status = TaskStatus.RUNNING.value
            row.version += 1
            row.lease_owner = self._lease_owner
            row.lease_expires_at = now + timedelta(seconds=self._lease_seconds)
            row.available_at = None
            row.payload = serialize_task(task)
            return task

    async def renew_lease(self, task_id: str) -> bool:
        now = datetime.now(tz=UTC)
        async with self._session_factory.begin() as session:
            row = await self._locked_row(session, task_id)
            if (
                row is None
                or row.status != TaskStatus.RUNNING.value
                or row.lease_owner != self._lease_owner
            ):
                return False
            row.lease_expires_at = now + timedelta(seconds=self._lease_seconds)
            return True

    async def requeue_retry(self, task: VerificationTask, *, delay_seconds: int) -> int:
        available_at = datetime.now(tz=UTC) + timedelta(seconds=delay_seconds)
        async with self._session_factory.begin() as session:
            row = await self._locked_row(session, task.task_id)
            if row is None:
                raise RuntimeError(f"任务不存在: {task.task_id}")
            row.retry_count += 1
            row.version += 1
            task.status = TaskStatus.QUEUED
            task.started_at = None
            task.finished_at = None
            task.error = None
            row.status = TaskStatus.QUEUED.value
            row.payload = serialize_task(task)
            row.available_at = available_at
            row.lease_owner = None
            row.lease_expires_at = None
            self._append_outbox(session, row, available_at=available_at)
            return row.retry_count

    async def release_lease(self, task_id: str) -> bool:
        async with self._session_factory.begin() as session:
            row = await self._locked_row(session, task_id)
            if row is None or row.lease_owner != self._lease_owner:
                return False
            task = deserialize_task(row.payload)
            task.status = TaskStatus.QUEUED
            task.started_at = None
            row.status = TaskStatus.QUEUED.value
            row.version += 1
            row.payload = serialize_task(task)
            row.lease_owner = None
            row.lease_expires_at = None
            row.available_at = datetime.now(tz=UTC)
            self._append_outbox(session, row, available_at=row.available_at)
            return True

    async def retry_count(self, task_id: str) -> int:
        async with self._session_factory() as session:
            row = await session.get(TaskRow, task_id)
            return 0 if row is None else row.retry_count

    async def ping(self) -> None:
        async with self._session_factory() as session:
            await session.execute(select(1))

    async def _locked_row(self, session: AsyncSession, task_id: str) -> TaskRow | None:
        result = await session.execute(
            select(TaskRow).where(TaskRow.task_id == task_id).with_for_update()
        )
        return result.scalar_one_or_none()

    def _append_outbox(
        self,
        session: AsyncSession,
        row: TaskRow,
        *,
        available_at: datetime | None,
    ) -> None:
        traceparent = _traceparent_from_trace_id(row.trace_id)
        session.add(
            OutboxRow(
                task_id=row.task_id,
                trace_id=row.trace_id,
                traceparent=traceparent,
                event_type="task.queued",
                sequence=row.version,
                payload={
                    "task_id": row.task_id,
                    "trace_id": row.trace_id,
                    "traceparent": traceparent,
                },
                available_at=available_at or datetime.now(tz=UTC),
            )
        )


def _traceparent_from_trace_id(trace_id: str) -> str:
    normalized = trace_id.removeprefix("trace_").replace("-", "")
    normalized = (normalized + "0" * 32)[:32]
    span_id = normalized[-16:]
    return f"00-{normalized}-{span_id}-01"
