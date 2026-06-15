from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from backlabel_verify_service.application.models import TaskStatus, VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineContext, PipelineNotSupportedError, PipelineRegistry
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    ArtifactIndexRepository,
    ExpectedFieldProvider,
    JobDispatcher,
    TaskRepository,
    TelemetryRecorder,
)
from backlabel_verify_service.domain.models import ArtifactReference, ArtifactStoragePointer, PipelineProfile, VerificationError
from backlabel_verify_service.domain.verification import compare_extractions


class SourceFileMissingError(RuntimeError):
    pass


class ExpectedFieldsNotFoundError(LookupError):
    pass


class PipelineResultInvalidError(RuntimeError):
    pass


class ProviderInvocationError(RuntimeError):
    pass


class VerifyDocumentUseCase:
    # application 层只负责编排任务状态、调用边界端口和汇总报告。
    def __init__(
        self,
        *,
        task_repository: TaskRepository,
        expected_field_provider: ExpectedFieldProvider,
        pipeline_registry: PipelineRegistry,
        artifact_index_repository: ArtifactIndexRepository,
        artifact_content_store: ArtifactContentStore,
        job_dispatcher: JobDispatcher,
        telemetry_recorder: TelemetryRecorder,
    ) -> None:
        self._task_repository = task_repository
        self._expected_field_provider = expected_field_provider
        self._pipeline_registry = pipeline_registry
        self._artifact_index_repository = artifact_index_repository
        self._artifact_content_store = artifact_content_store
        self._job_dispatcher = job_dispatcher
        self.telemetry_recorder = telemetry_recorder

    async def submit(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_id: str,
        pipeline_profile: PipelineProfile,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=pipeline_profile,
            filename=filename,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
        )
        await self._task_repository.save_task(task)
        task.source_file_ref = await self._save_source_file(task=task, file_bytes=file_bytes)
        task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
        await self._task_repository.update_task(task)
        self.telemetry_recorder.record_event(
            "task_submitted",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        await self._queue_task(task)
        return task

    async def submit_without_dispatch(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_id: str,
        pipeline_profile: PipelineProfile,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=pipeline_profile,
            filename=filename,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
        )
        await self._task_repository.save_task(task)
        task.source_file_ref = await self._save_source_file(task=task, file_bytes=file_bytes)
        task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
        task.status = TaskStatus.QUEUED
        await self._task_repository.update_task(task)
        self.telemetry_recorder.record_event(
            "task_submitted",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        self.telemetry_recorder.record_event(
            "task_queued",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        self.telemetry_recorder.record_task_queued(
            pipeline_profile=task.pipeline_profile.value,
            status="queued",
        )
        return task

    async def run(self, task_id: str) -> None:
        task = await self._task_repository.get_task(task_id)
        if task is None or task.status in (TaskStatus.SUCCEEDED, TaskStatus.FAILED):
            return

        claimed_task = await self._task_repository.claim_task(
            task_id,
            from_statuses=(TaskStatus.QUEUED, TaskStatus.PENDING),
            started_at=datetime.now(tz=UTC),
        )
        if claimed_task is None:
            return

        task = claimed_task
        self.telemetry_recorder.record_event(
            "task_started",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        task_started_at = perf_counter()

        try:
            source_file_bytes = await self._load_source_file(task)
            expected_fields = await self._fetch_expected_fields(task)
            runner = self._pipeline_registry.get_runner(task.pipeline_profile)
            try:
                pipeline_result = await runner.run(
                    PipelineContext(
                        task_id=task.task_id,
                        trace_id=task.trace_id,
                        filename=task.filename,
                        file_bytes=source_file_bytes,
                        document_id=task.document_id,
                        template_id=task.template_id,
                        debug=task.debug,
                        pipeline_profile=task.pipeline_profile,
                        expected_fields=expected_fields,
                    )
                )
            except TimeoutError:
                raise
            except Exception as error:
                raise ProviderInvocationError(str(error)) from error
            self._validate_pipeline_result(pipeline_result.extraction_items)
            await self._persist_pipeline_result(
                task,
                pipeline_result.stage_artifacts,
                pipeline_result.stage_metrics,
                pipeline_result.provider_events,
            )

            report = compare_extractions(
                expected_fields=expected_fields,
                extraction_items=pipeline_result.extraction_items,
                pipeline_profile=task.pipeline_profile,
            )
            await self._save_artifact(
                task=task,
                stage_name="verification_report",
                provider_name="verification-kernel",
                content_type="application/json",
                content=report.status.value,
            )
            report.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)

            task.report = report
            task.artifacts = report.artifacts
            task.status = TaskStatus.SUCCEEDED
            task.finished_at = datetime.now(tz=UTC)
            await self._task_repository.update_task(task)
            total_duration_ms = (perf_counter() - task_started_at) * 1000
            self._record_task_finished(task, total_duration_ms, status="succeeded")
        except Exception as error:
            task.status = TaskStatus.FAILED
            task.finished_at = datetime.now(tz=UTC)
            task.error = self._build_error(error)
            task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
            await self._task_repository.update_task(task)
            total_duration_ms = (perf_counter() - task_started_at) * 1000
            self._record_task_finished(task, total_duration_ms, status="failed")

    async def get_task(self, task_id: str) -> VerificationTask | None:
        return await self._task_repository.get_task(task_id)

    async def list_artifacts(self, task_id: str) -> list[ArtifactReference]:
        return await self._artifact_index_repository.list_by_task(task_id)

    def list_pipeline_capabilities(self) -> list[dict[str, object]]:
        return self._pipeline_registry.list_capabilities()

    async def run_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_id: str,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> list[VerificationTask]:
        results: list[VerificationTask] = []
        for pipeline_profile in pipeline_profiles:
            task = await self.submit_without_dispatch(
                filename=filename,
                file_bytes=file_bytes,
                document_id=document_id,
                pipeline_profile=pipeline_profile,
                template_id=None,
                debug=debug,
            )
            await self.run(task.task_id)
            finished_task = await self.get_task(task.task_id)
            if finished_task is not None:
                results.append(finished_task)
        return results

    async def _queue_task(self, task: VerificationTask) -> None:
        task.status = TaskStatus.QUEUED
        await self._task_repository.update_task(task)
        self.telemetry_recorder.record_event(
            "task_queued",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        self.telemetry_recorder.record_task_queued(
            pipeline_profile=task.pipeline_profile.value,
            status="queued",
        )
        await self._job_dispatcher.dispatch(task.task_id)

    async def _save_source_file(self, *, task: VerificationTask, file_bytes: bytes) -> ArtifactStoragePointer:
        artifact_id = f"artifact_{uuid4().hex}"
        storage_pointer = await self._artifact_content_store.put_bytes(
            task_id=task.task_id,
            artifact_id=artifact_id,
            content=file_bytes,
            content_type="application/octet-stream",
        )
        artifact = ArtifactReference(
            artifact_id=artifact_id,
            stage_name="source_file",
            provider_name="upload",
            content_type="application/octet-stream",
            storage_uri=storage_pointer.storage_uri,
            summary={
                "filename": task.filename,
                "contentLength": storage_pointer.content_length,
            },
        )
        await self._artifact_index_repository.save_reference(task.task_id, artifact)
        self.telemetry_recorder.record_artifact_stored(
            trace_id=task.trace_id,
            task_id=task.task_id,
            pipeline_profile=task.pipeline_profile.value,
            provider_name="upload",
            stage_name="source_file",
            content_type="application/octet-stream",
            content_length=storage_pointer.content_length,
        )
        return storage_pointer

    async def _load_source_file(self, task: VerificationTask) -> bytes:
        if task.source_file_ref is None:
            raise SourceFileMissingError(task.task_id)
        content = await self._artifact_content_store.get_bytes(task.source_file_ref.storage_key)
        if content is None:
            raise SourceFileMissingError(task.task_id)
        return content

    async def _fetch_expected_fields(self, task: VerificationTask) -> list[object]:
        try:
            fields = await self._expected_field_provider.fetch(task.document_id, task.template_id)
        except LookupError as error:
            raise ExpectedFieldsNotFoundError(task.document_id) from error
        if not fields:
            raise ExpectedFieldsNotFoundError(task.document_id)
        return fields

    def _validate_pipeline_result(self, extraction_items: list[object]) -> None:
        if extraction_items is None:
            raise PipelineResultInvalidError("pipeline returned no extraction items")

    async def _persist_pipeline_result(
        self,
        task: VerificationTask,
        stage_artifacts: list[object],
        stage_metrics: list[object],
        provider_events: list[dict[str, object]],
    ) -> None:
        for provider_event in provider_events:
            self.telemetry_recorder.record_event(
                "provider_event",
                task_id=task.task_id,
                trace_id=task.trace_id,
                pipeline_profile=task.pipeline_profile.value,
                **provider_event,
            )
        for metric in stage_metrics:
            self.telemetry_recorder.record_provider_stage(
                trace_id=task.trace_id,
                task_id=task.task_id,
                pipeline_profile=task.pipeline_profile.value,
                provider_name=metric.provider_name,
                stage_name=metric.stage_name,
                status=metric.status,
                duration_ms=metric.duration_ms,
            )

        for artifact in stage_artifacts:
            if not task.debug and not artifact.always_include:
                continue
            await self._save_artifact(
                task=task,
                stage_name=artifact.stage_name,
                provider_name=artifact.provider_name,
                content_type=artifact.content_type,
                content=artifact.content,
                summary=artifact.summary,
            )

    async def _save_artifact(
        self,
        *,
        task: VerificationTask,
        stage_name: str,
        provider_name: str,
        content_type: str,
        content: str,
        summary: dict[str, object] | None = None,
    ) -> None:
        artifact_id = f"artifact_{uuid4().hex}"
        content_bytes = content.encode("utf-8")
        storage_pointer = await self._artifact_content_store.put_bytes(
            task_id=task.task_id,
            artifact_id=artifact_id,
            content=content_bytes,
            content_type=content_type,
        )
        artifact = ArtifactReference(
            artifact_id=artifact_id,
            stage_name=stage_name,
            provider_name=provider_name,
            content_type=content_type,
            storage_uri=storage_pointer.storage_uri,
            summary={
                "contentLength": storage_pointer.content_length,
                "preview": content[:120],
                **(summary or {}),
            },
        )
        await self._artifact_index_repository.save_reference(task.task_id, artifact)
        self.telemetry_recorder.record_artifact_stored(
            trace_id=task.trace_id,
            task_id=task.task_id,
            pipeline_profile=task.pipeline_profile.value,
            provider_name=provider_name,
            stage_name=stage_name,
            content_type=content_type,
            content_length=storage_pointer.content_length,
        )

    def _build_error(self, error: Exception) -> VerificationError:
        if isinstance(error, SourceFileMissingError):
            return VerificationError(code="SOURCE_FILE_MISSING", message=str(error), retryable=False)
        if isinstance(error, PipelineNotSupportedError):
            return VerificationError(code="PIPELINE_NOT_SUPPORTED", message=str(error), retryable=False)
        if isinstance(error, ExpectedFieldsNotFoundError):
            return VerificationError(code="EXPECTED_FIELDS_NOT_FOUND", message=str(error), retryable=False)
        if isinstance(error, PipelineResultInvalidError):
            return VerificationError(code="PIPELINE_RESULT_INVALID", message=str(error), retryable=False)
        if isinstance(error, TimeoutError):
            return VerificationError(code="PROVIDER_TIMEOUT", message=str(error), retryable=True)
        if isinstance(error, ProviderInvocationError):
            return VerificationError(code="PROVIDER_INVOCATION_FAILED", message=str(error), retryable=False)
        return VerificationError(code="TASK_EXECUTION_FAILED", message=str(error), retryable=False)

    def _record_task_finished(self, task: VerificationTask, total_duration_ms: float, *, status: str) -> None:
        self.telemetry_recorder.record_event(
            "task_finished",
            task_id=task.task_id,
            trace_id=task.trace_id,
            status=task.status.value,
            pipeline_profile=task.pipeline_profile.value,
            total_duration_ms=total_duration_ms,
        )
        self.telemetry_recorder.record_task_finished(
            pipeline_profile=task.pipeline_profile.value,
            status=status,
            total_duration_ms=total_duration_ms,
        )
