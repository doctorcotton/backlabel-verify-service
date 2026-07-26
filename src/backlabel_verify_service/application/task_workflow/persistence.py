from __future__ import annotations

import hashlib
from uuid import uuid4

from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    ArtifactIndexRepository,
    TelemetryRecorder,
)
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
)


class TaskArtifactPersistence:
    def __init__(
        self,
        *,
        artifact_index_repository: ArtifactIndexRepository,
        artifact_content_store: ArtifactContentStore,
        telemetry_recorder: TelemetryRecorder,
    ) -> None:
        self._artifact_index_repository = artifact_index_repository
        self._artifact_content_store = artifact_content_store
        self._telemetry_recorder = telemetry_recorder

    async def persist_pipeline_result(
        self,
        *,
        task,
        stage_artifacts: list[object],
        stage_metrics: list[object],
        provider_events: list[dict[str, object]],
    ) -> None:
        for provider_event in provider_events:
            self._telemetry_recorder.record_event(
                "provider_event",
                task_id=task.task_id,
                trace_id=task.trace_id,
                pipeline_profile=task.pipeline_profile.value,
                **provider_event,
            )
        for metric in stage_metrics:
            self._telemetry_recorder.record_provider_stage(
                trace_id=task.trace_id,
                task_id=task.task_id,
                pipeline_profile=task.pipeline_profile.value,
                provider_name=metric.provider_name,
                stage_name=metric.stage_name,
                status=metric.status,
                duration_ms=metric.duration_ms,
                block_id=getattr(metric, "block_id", None),
                round_index=getattr(metric, "round_index", None),
                prompt_tokens=getattr(metric, "prompt_tokens", None),
                completion_tokens=getattr(metric, "completion_tokens", None),
            )

        for artifact in stage_artifacts:
            if not task.debug and not artifact.always_include:
                continue
            await self.save_artifact(
                task=task,
                stage_name=artifact.stage_name,
                provider_name=artifact.provider_name,
                content_type=artifact.content_type,
                content=artifact.content,
                summary=artifact.summary,
                artifact_id=getattr(artifact, "artifact_id", None),
                storage_pointer=getattr(artifact, "storage_pointer", None),
            )

    async def save_source_file(self, *, task, file_bytes: bytes, resolved_content_type: str) -> ArtifactStoragePointer:
        artifact_id = f"artifact_{uuid4().hex}"
        storage_pointer = await self._artifact_content_store.put_bytes(
            task_id=task.task_id,
            artifact_id=artifact_id,
            content=file_bytes,
            content_type=resolved_content_type,
        )
        artifact = ArtifactReference(
            artifact_id=artifact_id,
            stage_name="source_file",
            provider_name="upload",
            content_type=resolved_content_type,
            storage_uri=storage_pointer.storage_uri,
            summary={
                "filename": task.filename,
                "contentLength": storage_pointer.content_length,
            },
            sha256=storage_pointer.sha256,
            etag=storage_pointer.etag,
            content_length=storage_pointer.content_length,
        )
        await self._artifact_index_repository.save_reference(task.task_id, artifact)
        self._telemetry_recorder.record_artifact_stored(
            trace_id=task.trace_id,
            task_id=task.task_id,
            pipeline_profile=task.pipeline_profile.value,
            provider_name="upload",
            stage_name="source_file",
            content_type=resolved_content_type,
            content_length=storage_pointer.content_length,
        )
        return storage_pointer

    async def load_source_file(self, *, task, source_file_missing_error: type[Exception]) -> bytes:
        if task.source_file_ref is None:
            raise source_file_missing_error(task.task_id)
        content = await self._artifact_content_store.get_bytes(task.source_file_ref.storage_key)
        if content is None:
            raise source_file_missing_error(task.task_id)
        return content

    async def save_layout_evidence(self, *, task, content: bytes) -> ArtifactStoragePointer:
        artifact_id = f"artifact_{uuid4().hex}"
        storage_pointer = await self._artifact_content_store.put_bytes(
            task_id=task.task_id,
            artifact_id=artifact_id,
            content=content,
            content_type="application/json",
        )
        await self._artifact_index_repository.save_reference(
            task.task_id,
            ArtifactReference(
                artifact_id=artifact_id,
                stage_name="layout_evidence",
                provider_name="outline-structure-upload",
                content_type="application/json",
                storage_uri=storage_pointer.storage_uri,
                summary={"contentLength": storage_pointer.content_length},
                sha256=storage_pointer.sha256,
                etag=storage_pointer.etag,
                content_length=storage_pointer.content_length,
            ),
        )
        return storage_pointer

    async def load_layout_evidence(self, *, task) -> bytes | None:
        if task.layout_evidence_ref is None:
            return None
        return await self._artifact_content_store.get_bytes(task.layout_evidence_ref.storage_key)

    async def save_artifact(
        self,
        *,
        task,
        stage_name: str,
        provider_name: str,
        content_type: str,
        content: str | bytes | None,
        summary: dict[str, object] | None = None,
        artifact_id: str | None = None,
        storage_pointer: ArtifactStoragePointer | None = None,
    ) -> None:
        content_bytes = (
            None
            if content is None
            else content.encode("utf-8")
            if isinstance(content, str)
            else content
        )
        resolved_artifact_id = artifact_id or _stable_artifact_id(
            task_id=task.task_id,
            stage_name=stage_name,
            provider_name=provider_name,
            content=content_bytes,
        )
        if storage_pointer is None:
            if content_bytes is None:
                raise ValueError(f"artifact content missing for stage {stage_name}")
            storage_pointer = await self._artifact_content_store.put_bytes(
                task_id=task.task_id,
                artifact_id=resolved_artifact_id,
                content=content_bytes,
                content_type=content_type,
            )
        artifact_summary: dict[str, object] = {
            "contentLength": storage_pointer.content_length,
            **(summary or {}),
        }
        if isinstance(content, str):
            artifact_summary["preview"] = content[:120]
        artifact = ArtifactReference(
            artifact_id=resolved_artifact_id,
            stage_name=stage_name,
            provider_name=provider_name,
            content_type=content_type,
            storage_uri=storage_pointer.storage_uri,
            summary=artifact_summary,
            sha256=storage_pointer.sha256,
            etag=storage_pointer.etag,
            content_length=storage_pointer.content_length,
        )
        await self._artifact_index_repository.save_reference(task.task_id, artifact)
        self._telemetry_recorder.record_artifact_stored(
            trace_id=task.trace_id,
            task_id=task.task_id,
            pipeline_profile=task.pipeline_profile.value,
            provider_name=provider_name,
            stage_name=stage_name,
            content_type=content_type,
            content_length=storage_pointer.content_length,
        )


def _stable_artifact_id(
    *,
    task_id: str,
    stage_name: str,
    provider_name: str,
    content: bytes | None,
) -> str:
    digest = hashlib.sha256()
    for value in (task_id, stage_name, provider_name):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    if content is not None:
        digest.update(content)
    return f"artifact_{digest.hexdigest()[:32]}"
