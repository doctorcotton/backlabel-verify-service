from __future__ import annotations

from copy import deepcopy

from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
)


class InMemoryArtifactIndexRepository:
    def __init__(self) -> None:
        self._items_by_task: dict[str, list[ArtifactReference]] = {}
        self._items_by_id: dict[str, ArtifactReference] = {}

    async def save_reference(self, task_id: str, artifact: ArtifactReference) -> None:
        self._items_by_task.setdefault(task_id, []).append(deepcopy(artifact))
        self._items_by_id[artifact.artifact_id] = deepcopy(artifact)

    async def list_by_task(self, task_id: str) -> list[ArtifactReference]:
        return deepcopy(self._items_by_task.get(task_id, []))

    async def get_by_id(self, artifact_id: str) -> ArtifactReference | None:
        artifact = self._items_by_id.get(artifact_id)
        return deepcopy(artifact) if artifact is not None else None


class InMemoryArtifactContentStore:
    def __init__(self) -> None:
        self._contents: dict[str, bytes] = {}

    async def put_bytes(self, *, task_id: str, artifact_id: str, content: bytes, content_type: str) -> ArtifactStoragePointer:
        storage_key = f"{task_id}/{artifact_id}"
        self._contents[storage_key] = content
        return ArtifactStoragePointer(
            storage_key=storage_key,
            storage_uri=f"memory://artifacts/{storage_key}",
            content_length=len(content),
        )

    async def get_bytes(self, storage_key: str) -> bytes | None:
        return self._contents.get(storage_key)

    async def get_bytes_by_uri(self, storage_uri: str) -> bytes | None:
        """通过 artifact 对外 URI 读取内容，避免 presentation 层猜存储 key。"""

        prefix = "memory://artifacts/"
        if not storage_uri.startswith(prefix):
            return None
        return await self.get_bytes(storage_uri.removeprefix(prefix))
