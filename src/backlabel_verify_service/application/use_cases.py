from __future__ import annotations

import json
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from backlabel_verify_service.application.models import (
    ParsedDocument,
    PipelineBenchmarkFieldComparison,
    PipelineBenchmarkFieldResult,
    PipelineBenchmarkPipelineResult,
    TaskKind,
    TaskStatus,
    VerificationBenchmarkResult,
    VerificationTask,
)
from backlabel_verify_service.application.agent_block_verification_use_cases import (
    AgentBlockVerificationExecutionResult,
    AgentBlockVerifyDocumentUseCase,
)
from backlabel_verify_service.application.agent_verification_use_cases import AgentVerificationExecutionResult, AgentVerifyDocumentUseCase
from backlabel_verify_service.application.consensus_use_cases import ConsensusTranscribeDocumentUseCase
from backlabel_verify_service.application.pipeline_registry import PipelineContext, PipelineNotSupportedError, PipelineRegistry
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    ArtifactIndexRepository,
    ExpectedFieldProvider,
    JobDispatcher,
    StructuredDocumentParseError,
    StructuredDocumentParser,
    SourceDocumentPreprocessError,
    SourceDocumentPreprocessor,
    TaskRepository,
    TelemetryRecorder,
)
from backlabel_verify_service.application.transcription_use_cases import (
    TranscribeDocumentUseCase,
    VerifyTranscriptionUseCase,
)
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
    ExpectedFieldInput,
    FieldVerificationResult,
    PipelineProfile,
    VerificationError,
    VerificationStatus,
)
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
        source_document_preprocessor: SourceDocumentPreprocessor,
        structured_document_parser: StructuredDocumentParser | None = None,
        pipeline_registry: PipelineRegistry,
        artifact_index_repository: ArtifactIndexRepository,
        artifact_content_store: ArtifactContentStore,
        job_dispatcher: JobDispatcher,
        telemetry_recorder: TelemetryRecorder,
        transcribe_document_use_case: TranscribeDocumentUseCase | None = None,
        verify_transcription_use_case: VerifyTranscriptionUseCase | None = None,
        consensus_transcribe_document_use_case: ConsensusTranscribeDocumentUseCase | None = None,
        agent_verify_document_use_case: AgentVerifyDocumentUseCase | None = None,
        agent_block_verify_document_use_case: AgentBlockVerifyDocumentUseCase | None = None,
        extra_pipeline_capabilities: list[dict[str, object]] | None = None,
    ) -> None:
        self._task_repository = task_repository
        self._expected_field_provider = expected_field_provider
        self._source_document_preprocessor = source_document_preprocessor
        self._structured_document_parser = structured_document_parser
        self._pipeline_registry = pipeline_registry
        self._artifact_index_repository = artifact_index_repository
        self._artifact_content_store = artifact_content_store
        self._job_dispatcher = job_dispatcher
        self.telemetry_recorder = telemetry_recorder
        self._transcribe_document_use_case = transcribe_document_use_case
        self._verify_transcription_use_case = verify_transcription_use_case
        self._consensus_transcribe_document_use_case = consensus_transcribe_document_use_case
        self._agent_verify_document_use_case = agent_verify_document_use_case
        self._agent_block_verify_document_use_case = agent_block_verify_document_use_case
        self._extra_pipeline_capabilities = list(extra_pipeline_capabilities or [])

    async def submit(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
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
            content_type=content_type,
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

    async def submit_transcription(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=PipelineProfile.OCR_ONLY,
            filename=filename,
            content_type=content_type,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
            task_kind=TaskKind.TRANSCRIPTION,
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
            task_kind=task.task_kind.value,
        )
        await self._queue_task(task)
        return task

    async def submit_verification(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        expected_fields: list[ExpectedFieldInput],
        document_id: str | None,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
            filename=filename,
            content_type=content_type,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
            task_kind=TaskKind.VERIFICATION,
            expected_fields_input=list(expected_fields),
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
            task_kind=task.task_kind.value,
        )
        await self._queue_task(task)
        return task

    async def submit_consensus_transcription(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=PipelineProfile.OCR_ONLY,
            filename=filename,
            content_type=content_type,
            template_id=template_id,
            debug=debug,
            status=TaskStatus.PENDING,
            task_kind=TaskKind.CONSENSUS_TRANSCRIPTION,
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
            task_kind=task.task_kind.value,
        )
        await self._queue_task(task)
        return task

    async def submit_agent_verification(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        expected_fields: list[ExpectedFieldInput],
        document_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=PipelineProfile.AGENT_VLM_ONLY,
            filename=filename,
            content_type=content_type,
            template_id=None,
            debug=debug,
            status=TaskStatus.PENDING,
            task_kind=TaskKind.AGENT_VERIFICATION,
            expected_fields_input=list(expected_fields),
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
            task_kind=task.task_kind.value,
        )
        await self._queue_task(task)
        return task

    async def submit_agent_block_verification(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        expected_fields: list[ExpectedFieldInput],
        document_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        task = VerificationTask(
            task_id=f"task_{uuid4().hex}",
            trace_id=f"trace_{uuid4().hex}",
            document_id=document_id,
            pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
            filename=filename,
            content_type=content_type,
            template_id=None,
            debug=debug,
            status=TaskStatus.PENDING,
            task_kind=TaskKind.AGENT_BLOCK_VERIFICATION,
            expected_fields_input=list(expected_fields),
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
            task_kind=task.task_kind.value,
        )
        await self._queue_task(task)
        return task

    async def submit_without_dispatch(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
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
            content_type=content_type,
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
            if task.task_kind == TaskKind.LEGACY_VERIFY:
                await self._run_legacy_task(task)
            else:
                await self._run_modern_task(task)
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
        return self._pipeline_registry.list_capabilities() + list(self._extra_pipeline_capabilities)

    async def run_verification_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str,
        template_id: str | None,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> VerificationBenchmarkResult:
        if not pipeline_profiles:
            raise ValueError("benchmark 至少需要一条 pipeline")

        expected_fields = await self._resolve_expected_fields(
            document_id=document_id,
            template_id=template_id,
        )
        expected_field_inputs = [
            ExpectedFieldInput(
                field_key=field.field_key,
                expected_text=field.expected_text,
                comparison_rule=field.comparison_rule,
                required=True,
                review_confidence_threshold=field.review_confidence_threshold,
            )
            for field in expected_fields
        ]
        pipeline_results = [
            await self._run_benchmark_pipeline(
                filename=filename,
                file_bytes=file_bytes,
                content_type=content_type,
                document_id=document_id,
                expected_fields=expected_field_inputs,
                pipeline_profile=pipeline_profile,
                debug=debug,
            )
            for pipeline_profile in pipeline_profiles
        ]
        return VerificationBenchmarkResult(
            document_id=document_id,
            template_id=template_id,
            pipeline_results=pipeline_results,
            field_comparisons=self._build_benchmark_field_comparisons(
                expected_fields=expected_field_inputs,
                pipeline_results=pipeline_results,
            ),
        )

    async def run_benchmark(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str,
        pipeline_profiles: list[PipelineProfile],
        debug: bool,
    ) -> list[VerificationTask]:
        results: list[VerificationTask] = []
        for pipeline_profile in pipeline_profiles:
            task = await self.submit_without_dispatch(
                filename=filename,
                file_bytes=file_bytes,
                content_type=content_type,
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

    async def _run_legacy_task(self, task: VerificationTask) -> None:
        source_file_bytes = await self._load_source_file(task)
        parsed_document = await self._parse_structured_document(task=task, source_file_bytes=source_file_bytes)
        prepared_source = await self._prepare_source_document(task=task, source_file_bytes=source_file_bytes)
        expected_fields = await self._fetch_expected_fields(task)
        runner = self._pipeline_registry.get_runner(task.pipeline_profile)
        try:
            pipeline_result = await runner.run(
                PipelineContext(
                    task_id=task.task_id,
                    trace_id=task.trace_id,
                    filename=prepared_source.filename,
                    file_bytes=prepared_source.file_bytes,
                    document_id=task.document_id or "legacy-verify",
                    template_id=task.template_id,
                    debug=task.debug,
                    pipeline_profile=task.pipeline_profile or PipelineProfile.OCR_ONLY,
                    expected_fields=expected_fields,
                    source_filename=task.filename,
                    source_file_bytes=source_file_bytes,
                    source_content_type=task.content_type,
                    parsed_document=parsed_document,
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

    async def _run_modern_task(self, task: VerificationTask) -> None:
        if task.task_kind in {TaskKind.AGENT_BLOCK_VERIFICATION, TaskKind.VERIFICATION}:
            if self._agent_block_verify_document_use_case is None:
                raise RuntimeError("agent block verify document use case is not configured")
            source_file_bytes = await self._load_source_file(task)
            block_execution = await self._agent_block_verify_document_use_case.execute(
                task_id=task.task_id,
                filename=task.filename,
                content_type=task.content_type,
                source_file_bytes=source_file_bytes,
                expected_fields=task.expected_fields_input,
                document_id=task.document_id,
                debug=task.debug,
                trace_id=task.trace_id,
            )
            await self._persist_agent_block_verification_result(task, block_execution)
            return
        if task.task_kind == TaskKind.AGENT_VERIFICATION:
            if self._agent_verify_document_use_case is None:
                raise RuntimeError("agent verify document use case is not configured")
            source_file_bytes = await self._load_source_file(task)
            agent_execution = await self._agent_verify_document_use_case.execute(
                filename=task.filename,
                content_type=task.content_type,
                source_file_bytes=source_file_bytes,
                expected_fields=task.expected_fields_input,
                document_id=task.document_id,
                debug=task.debug,
                trace_id=task.trace_id,
            )
            await self._persist_agent_verification_result(task, agent_execution)
            return
        if task.task_kind == TaskKind.CONSENSUS_TRANSCRIPTION:
            if self._consensus_transcribe_document_use_case is None:
                raise RuntimeError("consensus transcribe document use case is not configured")
            source_file_bytes = await self._load_source_file(task)
            consensus_execution = await self._consensus_transcribe_document_use_case.execute(
                filename=task.filename,
                content_type=task.content_type,
                source_file_bytes=source_file_bytes,
                document_id=task.document_id,
                template_id=task.template_id,
                debug=task.debug,
            )
            await self._persist_pipeline_result(
                task,
                consensus_execution.stage_artifacts,
                consensus_execution.stage_metrics,
                consensus_execution.provider_events,
            )
            task.consensus_transcription = consensus_execution.consensus_transcription_result
            await self._save_artifact(
                task=task,
                stage_name="consensus_result",
                provider_name="consensus-react",
                content_type="application/json",
                content=json.dumps(self._serialize_consensus_result(task.consensus_transcription), ensure_ascii=False),
            )
            task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)
            return
        if self._transcribe_document_use_case is None:
            raise RuntimeError("transcribe document use case is not configured")
        source_file_bytes = await self._load_source_file(task)
        transcription_execution = await self._transcribe_document_use_case.execute(
            filename=task.filename,
            content_type=task.content_type,
            source_file_bytes=source_file_bytes,
            document_id=task.document_id,
            template_id=task.template_id,
            debug=task.debug,
        )
        await self._persist_pipeline_result(
            task,
            transcription_execution.stage_artifacts,
            transcription_execution.stage_metrics,
            transcription_execution.provider_events,
        )
        task.transcription = transcription_execution.transcription_result
        if task.task_kind == TaskKind.VERIFICATION:
            if self._verify_transcription_use_case is None:
                raise RuntimeError("verify transcription use case is not configured")
            prepared_source = transcription_execution.prepared_source
            verification_execution = await self._verify_transcription_use_case.execute(
                transcription_result=transcription_execution.transcription_result,
                expected_fields=task.expected_fields_input,
                pipeline_context=PipelineContext(
                    task_id=task.task_id,
                    trace_id=task.trace_id,
                    filename=prepared_source.filename,
                    file_bytes=prepared_source.file_bytes,
                    document_id=task.document_id or "verification-inline",
                    template_id=task.template_id,
                    debug=task.debug,
                    pipeline_profile=task.pipeline_profile or PipelineProfile.OCR_THEN_LLM,
                    expected_fields=[],
                    source_filename=task.filename,
                    source_file_bytes=source_file_bytes,
                    source_content_type=task.content_type,
                    parsed_document=transcription_execution.parsed_document,
                ),
            )
            await self._persist_pipeline_result(
                task,
                verification_execution.stage_artifacts,
                verification_execution.stage_metrics,
                [],
            )
            task.verification = verification_execution.verification_result
            await self._save_artifact(
                task=task,
                stage_name="verification_result",
                provider_name="verification-kernel-v2",
                content_type="application/json",
                content=json.dumps(self._serialize_verification_result(task.verification), ensure_ascii=False),
            )
        task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)

    async def _persist_agent_verification_result(
        self,
        task: VerificationTask,
        execution: AgentVerificationExecutionResult,
    ) -> None:
        await self._persist_pipeline_result(
            task,
            execution.stage_artifacts,
            execution.stage_metrics,
            execution.provider_events,
        )
        task.transcription = execution.transcription_result
        task.verification = execution.verification_result
        await self._save_artifact(
            task=task,
            stage_name="verification_result",
            provider_name="verification-kernel-v2",
            content_type="application/json",
            content=json.dumps(self._serialize_verification_result(task.verification), ensure_ascii=False),
        )
        task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)

    async def _persist_agent_block_verification_result(
        self,
        task: VerificationTask,
        execution: AgentBlockVerificationExecutionResult,
    ) -> None:
        await self._persist_pipeline_result(
            task,
            execution.stage_artifacts,
            execution.stage_metrics,
            execution.provider_events,
        )
        task.transcription = execution.transcription_result
        task.verification = execution.verification_result
        await self._save_artifact(
            task=task,
            stage_name="verification_result",
            provider_name="verification-kernel-v2",
            content_type="application/json",
            content=json.dumps(self._serialize_verification_result(task.verification), ensure_ascii=False),
        )
        task.artifacts = await self._artifact_index_repository.list_by_task(task.task_id)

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
        resolved_content_type = self._resolve_content_type(task.content_type)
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
        )
        await self._artifact_index_repository.save_reference(task.task_id, artifact)
        self.telemetry_recorder.record_artifact_stored(
            trace_id=task.trace_id,
            task_id=task.task_id,
            pipeline_profile=task.pipeline_profile.value,
            provider_name="upload",
            stage_name="source_file",
            content_type=resolved_content_type,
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

    async def _prepare_source_document(self, *, task: VerificationTask, source_file_bytes: bytes):
        try:
            prepared_source = await self._source_document_preprocessor.preprocess(
                filename=task.filename,
                content_type=task.content_type,
                file_bytes=source_file_bytes,
            )
        except SourceDocumentPreprocessError:
            raise
        except Exception as error:
            raise SourceDocumentPreprocessError(str(error)) from error

        if prepared_source.preprocessed:
            await self._save_artifact(
                task=task,
                stage_name="svg_to_png",
                provider_name=prepared_source.preprocessor_name or "source-document-preprocessor",
                content_type=prepared_source.content_type,
                content=prepared_source.file_bytes,
                summary={
                    "sourceFilename": task.filename,
                    "targetFilename": prepared_source.filename,
                    "sourceContentType": self._resolve_content_type(task.content_type),
                    "targetContentType": prepared_source.content_type,
                },
            )
            self.telemetry_recorder.record_event(
                "source_document_preprocessed",
                task_id=task.task_id,
                trace_id=task.trace_id,
                pipeline_profile=task.pipeline_profile.value,
                source_filename=task.filename,
                target_filename=prepared_source.filename,
                source_content_type=self._resolve_content_type(task.content_type),
                target_content_type=prepared_source.content_type,
            )
        return prepared_source

    async def _parse_structured_document(
        self,
        *,
        task: VerificationTask,
        source_file_bytes: bytes,
    ) -> ParsedDocument | None:
        if self._structured_document_parser is None:
            return None
        if not self._is_pdf(task.filename, task.content_type):
            return None
        try:
            parsed_document = await self._structured_document_parser.parse(
                filename=task.filename,
                content_type=task.content_type,
                file_bytes=source_file_bytes,
            )
        except StructuredDocumentParseError:
            raise
        except Exception as error:
            raise StructuredDocumentParseError(str(error)) from error

        await self._save_artifact(
            task=task,
            stage_name="document_parse",
            provider_name=parsed_document.parser_name,
            content_type="application/json",
            content=json.dumps(self._serialize_parsed_document(parsed_document), ensure_ascii=False),
            summary={
                "pageCount": len(parsed_document.pages),
                "blockCount": len(parsed_document.blocks),
                **parsed_document.raw_summary,
            },
        )
        self.telemetry_recorder.record_event(
            "structured_document_parsed",
            task_id=task.task_id,
            trace_id=task.trace_id,
            pipeline_profile=task.pipeline_profile.value,
            parser_name=parsed_document.parser_name,
            page_count=len(parsed_document.pages),
            block_count=len(parsed_document.blocks),
        )
        return parsed_document

    async def _fetch_expected_fields(self, task: VerificationTask) -> list[object]:
        try:
            fields = await self._resolve_expected_fields(
                document_id=task.document_id,
                template_id=task.template_id,
            )
        except LookupError as error:
            raise ExpectedFieldsNotFoundError(task.document_id) from error
        return fields

    async def _resolve_expected_fields(
        self,
        *,
        document_id: str | None,
        template_id: str | None,
    ) -> list[object]:
        try:
            fields = await self._expected_field_provider.fetch(document_id, template_id)
        except LookupError as error:
            raise ExpectedFieldsNotFoundError(document_id) from error
        if not fields:
            raise ExpectedFieldsNotFoundError(document_id)
        return fields

    async def _run_benchmark_pipeline(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str,
        expected_fields: list[ExpectedFieldInput],
        pipeline_profile: PipelineProfile,
        debug: bool,
    ) -> PipelineBenchmarkPipelineResult:
        if pipeline_profile == PipelineProfile.AGENT_VLM_ONLY:
            if self._agent_verify_document_use_case is None:
                raise PipelineNotSupportedError(pipeline_profile.value)
            execution = await self._agent_verify_document_use_case.execute(
                filename=filename,
                content_type=content_type,
                source_file_bytes=file_bytes,
                expected_fields=expected_fields,
                document_id=document_id,
                debug=debug,
                trace_id=f"benchmark_trace_{uuid4().hex}",
            )
            return PipelineBenchmarkPipelineResult(
                pipeline_profile=pipeline_profile,
                verification_result=execution.verification_result,
            )
        if pipeline_profile == PipelineProfile.AGENT_BLOCK_VLM:
            if self._agent_block_verify_document_use_case is None:
                raise PipelineNotSupportedError(pipeline_profile.value)
            execution = await self._agent_block_verify_document_use_case.execute(
                task_id=f"benchmark_task_{uuid4().hex}",
                filename=filename,
                content_type=content_type,
                source_file_bytes=file_bytes,
                expected_fields=expected_fields,
                document_id=document_id,
                debug=debug,
                trace_id=f"benchmark_trace_{uuid4().hex}",
            )
            return PipelineBenchmarkPipelineResult(
                pipeline_profile=pipeline_profile,
                verification_result=execution.verification_result,
            )
        raise PipelineNotSupportedError(pipeline_profile.value)

    def _build_benchmark_field_comparisons(
        self,
        *,
        expected_fields: list[ExpectedFieldInput],
        pipeline_results: list[PipelineBenchmarkPipelineResult],
    ) -> list[PipelineBenchmarkFieldComparison]:
        comparisons: list[PipelineBenchmarkFieldComparison] = []
        for expected_field in expected_fields:
            pipeline_items = [
                PipelineBenchmarkFieldResult(
                    pipeline_profile=pipeline_result.pipeline_profile,
                    field_result=self._find_pipeline_field_result(
                        pipeline_result=pipeline_result,
                        expected_field=expected_field,
                    ),
                )
                for pipeline_result in pipeline_results
            ]
            comparisons.append(
                PipelineBenchmarkFieldComparison(
                    field_key=expected_field.field_key,
                    expected_text=expected_field.expected_text,
                    pipeline_items=pipeline_items,
                )
            )
        return comparisons

    def _find_pipeline_field_result(
        self,
        *,
        pipeline_result: PipelineBenchmarkPipelineResult,
        expected_field: ExpectedFieldInput,
    ) -> FieldVerificationResult:
        for item in pipeline_result.verification_result.items:
            if item.field_key == expected_field.field_key:
                return item
        return FieldVerificationResult(
            field_key=expected_field.field_key,
            expected_text=expected_field.expected_text,
            actual_text="",
            status=VerificationStatus.FAIL,
            matched_rule=expected_field.comparison_rule.value,
            decision_reason="benchmark_pipeline_missing_field",
            recognized_text="",
        )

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
                block_id=getattr(metric, "block_id", None),
                round_index=getattr(metric, "round_index", None),
                prompt_tokens=getattr(metric, "prompt_tokens", None),
                completion_tokens=getattr(metric, "completion_tokens", None),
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
                artifact_id=getattr(artifact, "artifact_id", None),
                storage_pointer=getattr(artifact, "storage_pointer", None),
            )

    async def _save_artifact(
        self,
        *,
        task: VerificationTask,
        stage_name: str,
        provider_name: str,
        content_type: str,
        content: str | bytes | None,
        summary: dict[str, object] | None = None,
        artifact_id: str | None = None,
        storage_pointer: ArtifactStoragePointer | None = None,
    ) -> None:
        resolved_artifact_id = artifact_id or f"artifact_{uuid4().hex}"
        if storage_pointer is None:
            if content is None:
                raise ValueError(f"artifact content missing for stage {stage_name}")
            content_bytes = content.encode("utf-8") if isinstance(content, str) else content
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
        if isinstance(error, SourceDocumentPreprocessError):
            return VerificationError(code="SOURCE_FILE_PREPROCESS_FAILED", message=str(error), retryable=False)
        if isinstance(error, StructuredDocumentParseError):
            return VerificationError(code="STRUCTURED_DOCUMENT_PARSE_FAILED", message=str(error), retryable=False)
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

    def _resolve_content_type(self, content_type: str | None) -> str:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        return normalized_content_type or "application/octet-stream"

    def _is_pdf(self, filename: str, content_type: str | None) -> bool:
        normalized_content_type = self._resolve_content_type(content_type)
        return normalized_content_type == "application/pdf" or filename.lower().endswith(".pdf")

    def _serialize_parsed_document(self, parsed_document: ParsedDocument) -> dict[str, object]:
        return {
            "filename": parsed_document.filename,
            "contentType": parsed_document.content_type,
            "parserName": parsed_document.parser_name,
            "pageCount": len(parsed_document.pages),
            "blockCount": len(parsed_document.blocks),
            "pages": [
                {
                    "pageNumber": page.page_number,
                    "width": page.width,
                    "height": page.height,
                    "mimeType": page.image_ref.mime_type,
                }
                for page in parsed_document.pages
            ],
            "blocks": [
                {
                    "blockId": block.block_id,
                    "pageNumber": block.page_number,
                    "blockType": block.block_type,
                    "text": block.text,
                    "readingOrder": block.reading_order,
                    "coordinateSpace": block.coordinate_space.value,
                    "bbox": {
                        "left": block.bounding_box.left,
                        "top": block.bounding_box.top,
                        "width": block.bounding_box.width,
                        "height": block.bounding_box.height,
                    },
                    "confidence": {
                        "text": block.confidence.text if block.confidence is not None else None,
                        "layout": block.confidence.layout if block.confidence is not None else None,
                    },
                }
                for block in parsed_document.blocks
            ],
        }

    def _serialize_verification_result(self, verification_result) -> dict[str, object]:
        return {
            "status": verification_result.status.value,
            "summary": {
                "checkedFieldCount": verification_result.summary.checked_field_count,
                "passCount": verification_result.summary.pass_count,
                "failCount": verification_result.summary.fail_count,
                "reviewCount": verification_result.summary.review_count,
            },
            "items": [
                {
                    "fieldKey": item.field_key,
                    "expectedText": item.expected_text,
                    "actualText": item.actual_text,
                    "status": item.status.value,
                    "matchedRule": item.matched_rule,
                    "decisionReason": item.decision_reason,
                    "recognizedText": item.recognized_text,
                    "diffs": item.diffs,
                }
                for item in verification_result.items
            ],
        }

    def _serialize_consensus_result(self, consensus_result) -> dict[str, object]:
        return {
            "summary": {
                "totalBlockCount": consensus_result.summary.total_block_count,
                "agreedBlockCount": consensus_result.summary.agreed_block_count,
                "reviewBlockCount": consensus_result.summary.review_block_count,
                "providerNames": consensus_result.summary.provider_names,
            },
            "fullText": consensus_result.full_text,
            "blocks": [
                {
                    "blockId": block.block_id,
                    "blockType": block.block_type,
                    "bbox": {
                        "left": block.bounding_box.left,
                        "top": block.bounding_box.top,
                        "width": block.bounding_box.width,
                        "height": block.bounding_box.height,
                    },
                    "finalText": block.final_text,
                    "consensusStatus": block.consensus_status.value,
                    "recheckCount": block.recheck_count,
                    "candidates": [
                        {
                            "providerName": candidate.provider_name,
                            "round": candidate.round_index,
                            "text": candidate.text,
                            "confidence": candidate.confidence,
                            "normalizedText": candidate.normalized_text,
                        }
                        for candidate in block.candidates
                    ],
                }
                for block in consensus_result.blocks
            ],
            "reviewItems": [
                {
                    "blockId": item.block_id,
                    "reason": item.reason,
                    "focusBbox": {
                        "left": item.focus_bounding_box.left,
                        "top": item.focus_bounding_box.top,
                        "width": item.focus_bounding_box.width,
                        "height": item.focus_bounding_box.height,
                    },
                    "providerDisagreements": item.provider_disagreements,
                }
                for item in consensus_result.review_items
            ],
        }
