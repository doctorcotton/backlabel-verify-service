from __future__ import annotations

from dataclasses import replace

from backlabel_verify_service.application.models import ArtifactRecord, VerificationTask


class InMemoryTaskRepository:
    def __init__(self) -> None:
        self._tasks: dict[str, VerificationTask] = {}

    async def save_task(self, task: VerificationTask) -> None:
        self._tasks[task.task_id] = task

    async def get_task(self, task_id: str) -> VerificationTask | None:
        task = self._tasks.get(task_id)
        return replace(task) if task is not None else None

    async def update_task(self, task: VerificationTask) -> None:
        self._tasks[task.task_id] = task

    async def save_artifact(self, task_id: str, artifact: ArtifactRecord) -> None:
        task = self._tasks[task_id]
        task.artifacts.append(artifact)
        self._tasks[task_id] = task

    async def list_artifacts(self, task_id: str) -> list[ArtifactRecord]:
        task = self._tasks.get(task_id)
        if task is None:
            return []
        return [replace(artifact) for artifact in task.artifacts]
