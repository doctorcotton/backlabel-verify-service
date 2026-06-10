from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from backlabel_verify_service.application.models import TaskStatus, VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineContext, PipelineRegistry
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    ArtifactIndexRepository,
    ExpectedFieldProvider,
    TaskRepository,
    TelemetryRecorder,
)
from backlabel_verify_service.domain.models import ArtifactReference, PipelineProfile, VerificationError
from backlabel_verify_service.domain.verification import compare_extractions


class VerifyDocumentUseCase:
    # application 层只负责编排，不直接承载 provider 细节。
    def __init__(
        self,
        *,
        task_repository: TaskRepository,
        expected_field_provider: ExpectedFieldProvider,
        pipeline_registry: PipelineRegistry,
        artifact_index_repository: ArtifactIndexRepository,
        artifact_content_store: ArtifactContentStore,
        telemetry_recorder: TelemetryRecorder,
    ) -> None:
        self._task_repository = task_repository
        self._expected_field_provider = expected_field_provider
        self._pipeline_registry = pipeline_registry
        self._artifact_index_repository = artifact_index_repository
        self._artifact_content_store = artifact_content_store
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
            source_file_bytes=file_bytes,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
        )
        await self._task_repository.save_task(task)
        await self._save_artifact(
            task_id=task.task_id,
            pipeline_profile=task.pipeline_profile,
            stage_name="source_file",
            provider_name="upload",
            content_type="application/octet-stream",
            content=f"{filename}:{len(file_bytes)}",
        )
        task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
        await self._task_repository.update_task(task)
        self.telemetry_recorder.record_event(
            "task_submitted",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        return task

    async def run(self, task_id: str) -> None:
        task = await self._task_repository.get_task(task_id)
        if task is None:
            return

        task.status = TaskStatus.RUNNING
        await self._task_repository.update_task(task)
        self.telemetry_recorder.record_event(
            "task_started",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
        )
        task_started_at = perf_counter()

        try:
            expected_fields = await self._expected_field_provider.fetch(task.document_id, task.template_id)
            rasterizer_started_at = perf_counter()
            await self._save_artifact(
                task_id=task.task_id,
                pipeline_profile=task.pipeline_profile,
                stage_name="rasterized_image",
                provider_name="mock-rasterizer",
                content_type="application/json",
                content='{"mode":"bitmap"}',
            )
            self.telemetry_recorder.record_provider_stage(
                pipeline_profile=task.pipeline_profile.value,
                provider_name="mock-rasterizer",
                stage_name="rasterize",
                status="succeeded",
                duration_ms=(perf_counter() - rasterizer_started_at) * 1000,
            )
            roi_started_at = perf_counter()
            await self._save_artifact(
                task_id=task.task_id,
                pipeline_profile=task.pipeline_profile,
                stage_name="backlabel_roi",
                provider_name="mock-roi",
                content_type="application/json",
                content='{"region":"right-panel"}',
            )
            self.telemetry_recorder.record_provider_stage(
                pipeline_profile=task.pipeline_profile.value,
                provider_name="mock-roi",
                stage_name="roi_detection",
                status="succeeded",
                duration_ms=(perf_counter() - roi_started_at) * 1000,
            )

            runner = self._pipeline_registry.get_runner(task.pipeline_profile)
            context = PipelineContext(
                task_id=task.task_id,
                trace_id=task.trace_id,
                filename=task.filename,
                file_bytes=task.source_file_bytes,
                document_id=task.document_id,
                template_id=task.template_id,
                debug=task.debug,
                pipeline_profile=task.pipeline_profile,
                provider_stage_recorder=lambda provider_name, stage_name, duration_ms, status: self.telemetry_recorder.record_provider_stage(
                    pipeline_profile=task.pipeline_profile.value,
                    provider_name=provider_name,
                    stage_name=stage_name,
                    status=status,
                    duration_ms=duration_ms,
                ),
            )
            extraction_items = await runner.run(context)
            await self._save_artifact(
                task_id=task.task_id,
                pipeline_profile=task.pipeline_profile,
                stage_name="canonical_extraction",
                provider_name=runner.providers[-1],
                content_type="application/json",
                content=str(len(extraction_items)),
            )

            report = compare_extractions(
                expected_fields=expected_fields,
                extraction_items=extraction_items,
                pipeline_profile=task.pipeline_profile,
            )
            report.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
            await self._save_artifact(
                task_id=task.task_id,
                pipeline_profile=task.pipeline_profile,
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
                status="succeeded",
                total_duration_ms=total_duration_ms,
            )
        except Exception as error:
            task.status = TaskStatus.FAILED
            task.finished_at = datetime.now(tz=UTC)
            task.error = VerificationError(
                code="TASK_EXECUTION_FAILED",
                message=str(error),
                retryable=False,
            )
            task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
            await self._task_repository.update_task(task)
            total_duration_ms = (perf_counter() - task_started_at) * 1000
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
                status="failed",
                total_duration_ms=total_duration_ms,
            )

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
            task = await self.submit(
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

    async def _save_artifact(
        self,
        *,
        task_id: str,
        pipeline_profile: PipelineProfile,
        stage_name: str,
        provider_name: str,
        content_type: str,
        content: str,
    ) -> None:
        artifact_id = f"artifact_{uuid4().hex}"
        content_bytes = content.encode("utf-8")
        storage_pointer = await self._artifact_content_store.put_bytes(
            task_id=task_id,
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
            },
        )
        await self._artifact_index_repository.save_reference(task_id, artifact)
        self.telemetry_recorder.record_artifact_stored(
            pipeline_profile=pipeline_profile.value,
            provider_name=provider_name,
            stage_name=stage_name,
            content_type=content_type,
            content_length=storage_pointer.content_length,
        )
