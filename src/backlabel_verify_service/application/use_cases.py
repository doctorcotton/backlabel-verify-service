from __future__ import annotations

import json
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from backlabel_verify_service.application.agent_block_verification_use_cases import (
    AgentBlockVerificationExecutionResult,
    AgentBlockVerifyDocumentUseCase,
)
from backlabel_verify_service.application.agent_verification_use_cases import (
    AgentVerificationExecutionResult,
    AgentVerifyDocumentUseCase,
)
from backlabel_verify_service.application.consensus_use_cases import (
    ConsensusTranscribeDocumentUseCase,
)
from backlabel_verify_service.application.models import (
    ParsedDocument,
    TaskKind,
    TaskStatus,
    VerificationBenchmarkResult,
    VerificationTask,
)
from backlabel_verify_service.application.pipeline_registry import (
    PipelineContext,
    PipelineRegistry,
)
from backlabel_verify_service.application.ports import (
    AgentRuntimeSelector,
    ArtifactContentStore,
    ArtifactIndexRepository,
    ExpectedFieldProvider,
    JobDispatcher,
    JobQueueSaturatedError,
    SourceDocumentPreprocessError,
    SourceDocumentPreprocessor,
    StructuredDocumentParseError,
    StructuredDocumentParser,
    TaskRepository,
    TelemetryRecorder,
)
from backlabel_verify_service.application.task_workflow import (
    BenchmarkWorkflow,
    ExpectedFieldResolver,
    PipelineResultInvalidError,
    ProviderInvocationError,
    SourceFileMissingError,
    TaskArtifactPersistence,
    build_task_error,
    serialize_consensus_result,
    serialize_parsed_document,
    serialize_verification_result,
)
from backlabel_verify_service.application.transcription_use_cases import (
    TranscribeDocumentUseCase,
    VerifyTranscriptionUseCase,
)
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
    ExpectedFieldInput,
    PipelineProfile,
    VerificationError,
)
from backlabel_verify_service.domain.verification import compare_extractions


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
        agent_runtime_selector: AgentRuntimeSelector | None = None,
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
        self._agent_runtime_selector = agent_runtime_selector
        self._expected_field_resolver = ExpectedFieldResolver(expected_field_provider)
        self._artifact_persistence = TaskArtifactPersistence(
            artifact_index_repository=artifact_index_repository,
            artifact_content_store=artifact_content_store,
            telemetry_recorder=telemetry_recorder,
        )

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
        self._assign_agent_runtime(task)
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
        expected_full_text: str | None,
        layout_evidence_bytes: bytes | None = None,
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
            expected_full_text=expected_full_text,
        )
        self._assign_agent_runtime(task)
        await self._task_repository.save_task(task)
        task.source_file_ref = await self._save_source_file(task=task, file_bytes=file_bytes)
        if layout_evidence_bytes is not None:
            task.layout_evidence_ref = await self._artifact_persistence.save_layout_evidence(
                task=task,
                content=layout_evidence_bytes,
            )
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
        self._assign_agent_runtime(task)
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
        self._assign_agent_runtime(task)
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

    async def get_artifact_content(self, task_id: str, artifact_id: str) -> tuple[ArtifactReference, bytes] | None:
        """只允许读取当前任务所属 artifact，防止通过 ID 跨任务取内容。"""

        artifact = next(
            (item for item in await self._artifact_index_repository.list_by_task(task_id) if item.artifact_id == artifact_id),
            None,
        )
        if artifact is None:
            return None
        content = await self._artifact_content_store.get_bytes_by_uri(artifact.storage_uri)
        if content is None:
            return None
        return artifact, content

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
        workflow = BenchmarkWorkflow(
            agent_verify_document_use_case=self._agent_verify_document_use_case,
            agent_block_verify_document_use_case=self._agent_block_verify_document_use_case,
            submit_without_dispatch=self.submit_without_dispatch,
            run_task=self.run,
            get_task=self.get_task,
            resolve_expected_fields=self._expected_field_resolver.resolve,
        )
        return await workflow.run_verification_benchmark(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            template_id=template_id,
            pipeline_profiles=pipeline_profiles,
            debug=debug,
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
        workflow = BenchmarkWorkflow(
            agent_verify_document_use_case=self._agent_verify_document_use_case,
            agent_block_verify_document_use_case=self._agent_block_verify_document_use_case,
            submit_without_dispatch=self.submit_without_dispatch,
            run_task=self.run,
            get_task=self.get_task,
            resolve_expected_fields=self._expected_field_resolver.resolve,
        )
        return await workflow.run_benchmark(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            pipeline_profiles=pipeline_profiles,
            debug=debug,
        )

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
        await self._artifact_persistence.save_artifact(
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
                expected_full_text=task.expected_full_text,
                layout_evidence_bytes=await self._artifact_persistence.load_layout_evidence(task=task),
                document_id=task.document_id,
                debug=task.debug,
                trace_id=task.trace_id,
                agent_runtime_engine=task.agent_runtime_engine,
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
            await self._artifact_persistence.save_artifact(
                task=task,
                stage_name="consensus_result",
                provider_name="consensus-react",
                content_type="application/json",
                content=json.dumps(serialize_consensus_result(task.consensus_transcription), ensure_ascii=False),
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
            await self._artifact_persistence.save_artifact(
                task=task,
                stage_name="verification_result",
                provider_name="verification-kernel-v2",
                content_type="application/json",
                content=json.dumps(serialize_verification_result(task.verification), ensure_ascii=False),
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
        await self._artifact_persistence.save_artifact(
            task=task,
            stage_name="verification_result",
            provider_name="verification-kernel-v2",
            content_type="application/json",
            content=json.dumps(serialize_verification_result(task.verification), ensure_ascii=False),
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
        await self._artifact_persistence.save_artifact(
            task=task,
            stage_name="verification_result",
            provider_name="verification-kernel-v2",
            content_type="application/json",
            content=json.dumps(serialize_verification_result(task.verification), ensure_ascii=False),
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
        try:
            await self._job_dispatcher.dispatch(task.task_id)
        except JobQueueSaturatedError:
            task.status = TaskStatus.FAILED
            task.finished_at = datetime.now(tz=UTC)
            task.error = VerificationError(
                code="task_queue_saturated",
                message="任务队列已满，请稍后重试",
                retryable=True,
            )
            await self._task_repository.update_task(task)
            self.telemetry_recorder.record_event(
                "task_queue_rejected",
                task_id=task.task_id,
                trace_id=task.trace_id,
                pipeline_profile=task.pipeline_profile.value,
            )
            self.telemetry_recorder.record_task_queued(
                pipeline_profile=task.pipeline_profile.value,
                status="rejected",
            )
            self._record_queue_state(task.pipeline_profile.value)
            raise
        self._record_queue_state(task.pipeline_profile.value)

    def _record_queue_state(self, pipeline_profile: str) -> None:
        self.telemetry_recorder.record_task_queue_state(
            pipeline_profile=pipeline_profile,
            queue_depth=int(getattr(self._job_dispatcher, "queue_depth", 0)),
            rejected_count=int(getattr(self._job_dispatcher, "rejected_count", 0)),
        )

    async def _save_source_file(self, *, task: VerificationTask, file_bytes: bytes) -> ArtifactStoragePointer:
        resolved_content_type = self._resolve_content_type(task.content_type)
        return await self._artifact_persistence.save_source_file(
            task=task,
            file_bytes=file_bytes,
            resolved_content_type=resolved_content_type,
        )

    async def _load_source_file(self, task: VerificationTask) -> bytes:
        return await self._artifact_persistence.load_source_file(
            task=task,
            source_file_missing_error=SourceFileMissingError,
        )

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
            await self._artifact_persistence.save_artifact(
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

        await self._artifact_persistence.save_artifact(
            task=task,
            stage_name="document_parse",
            provider_name=parsed_document.parser_name,
            content_type="application/json",
            content=json.dumps(serialize_parsed_document(parsed_document), ensure_ascii=False),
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
        return await self._expected_field_resolver.fetch_for_task(
            document_id=task.document_id,
            template_id=task.template_id,
        )

    async def _resolve_expected_fields(
        self,
        *,
        document_id: str | None,
        template_id: str | None,
    ) -> list[object]:
        return await self._expected_field_resolver.resolve(
            document_id=document_id,
            template_id=template_id,
        )

    def _validate_pipeline_result(self, extraction_items: list[object]) -> None:
        if extraction_items is None:
            raise PipelineResultInvalidError("pipeline returned no extraction items")

    def _assign_agent_runtime(self, task: VerificationTask) -> None:
        if (
            task.pipeline_profile == PipelineProfile.AGENT_BLOCK_VLM
            and self._agent_runtime_selector is not None
        ):
            task.agent_runtime_engine = self._agent_runtime_selector.select(
                task.task_id
            )

    async def _persist_pipeline_result(
        self,
        task: VerificationTask,
        stage_artifacts: list[object],
        stage_metrics: list[object],
        provider_events: list[dict[str, object]],
    ) -> None:
        await self._artifact_persistence.persist_pipeline_result(
            task=task,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
            provider_events=provider_events,
        )

    def _build_error(self, error: Exception) -> VerificationError:
        return build_task_error(error)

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
