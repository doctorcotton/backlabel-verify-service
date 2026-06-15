from __future__ import annotations

from copy import deepcopy
from datetime import datetime

from backlabel_verify_service.application.models import TaskStatus, VerificationTask


class InMemoryTaskRepository:
    # 用内存仓储模拟持久化语义，先把状态流转和幂等约束做实。
    def __init__(self) -> None:
        self._tasks: dict[str, VerificationTask] = {}

    async def save_task(self, task: VerificationTask) -> None:
        self._tasks[task.task_id] = deepcopy(task)

    async def get_task(self, task_id: str) -> VerificationTask | None:
        task = self._tasks.get(task_id)
        return deepcopy(task) if task is not None else None

    async def update_task(self, task: VerificationTask) -> None:
        self._tasks[task.task_id] = deepcopy(task)

    async def claim_task(
        self,
        task_id: str,
        *,
        from_statuses: tuple[TaskStatus, ...],
        started_at: datetime,
    ) -> VerificationTask | None:
        task = self._tasks.get(task_id)
        if task is None or task.status not in from_statuses:
            return None
        claimed_task = deepcopy(task)
        claimed_task.status = TaskStatus.RUNNING
        claimed_task.started_at = started_at
        self._tasks[task_id] = deepcopy(claimed_task)
        return claimed_task
