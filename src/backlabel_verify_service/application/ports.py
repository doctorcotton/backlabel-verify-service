from __future__ import annotations

from typing import Protocol

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import ArtifactReference, ArtifactStoragePointer, CanonicalExtractionItem, ExpectedField, PipelineProfile


class TaskRepository(Protocol):
    async def save_task(self, task: VerificationTask) -> None: ...
    async def get_task(self, task_id: str) -> VerificationTask | None: ...
    async def update_task(self, task: VerificationTask) -> None: ...


class ExpectedFieldProvider(Protocol):
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]: ...


class ArtifactIndexRepository(Protocol):
    async def save_reference(self, task_id: str, artifact: ArtifactReference) -> None: ...
    async def list_by_task(self, task_id: str) -> list[ArtifactReference]: ...
    async def get_by_id(self, artifact_id: str) -> ArtifactReference | None: ...


class ArtifactContentStore(Protocol):
    async def put_bytes(self, *, task_id: str, artifact_id: str, content: bytes, content_type: str) -> ArtifactStoragePointer: ...
    async def get_bytes(self, storage_key: str) -> bytes | None: ...


class PipelineRunner(Protocol):
    profile: PipelineProfile
    providers: list[str]

    async def run(self, context: PipelineContext) -> list[CanonicalExtractionItem]: ...


class TelemetryRecorder(Protocol):
    def record_event(self, name: str, **payload: object) -> None: ...
    def record_task_finished(self, *, pipeline_profile: str, status: str, total_duration_ms: float) -> None: ...
    def record_provider_stage(self, *, pipeline_profile: str, provider_name: str, stage_name: str, status: str, duration_ms: float) -> None: ...
    def record_artifact_stored(
        self,
        *,
        pipeline_profile: str,
        provider_name: str,
        stage_name: str,
        content_type: str,
        content_length: int,
    ) -> None: ...
    def render_metrics(self) -> str: ...
