from __future__ import annotations

from copy import deepcopy

from backlabel_verify_service.application.models import VerificationTask
class InMemoryTaskRepository:
    def __init__(self) -> None:
        self._tasks: dict[str, VerificationTask] = {}

    async def save_task(self, task: VerificationTask) -> None:
        self._tasks[task.task_id] = deepcopy(task)

    async def get_task(self, task_id: str) -> VerificationTask | None:
        task = self._tasks.get(task_id)
        return deepcopy(task) if task is not None else None

    async def update_task(self, task: VerificationTask) -> None:
        self._tasks[task.task_id] = deepcopy(task)
