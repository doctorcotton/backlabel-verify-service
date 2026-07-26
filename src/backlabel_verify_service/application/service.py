from __future__ import annotations

from backlabel_verify_service.application.models import (
    VerificationBenchmarkResult,
    VerificationTask,
)
from backlabel_verify_service.application.ports import (
    BlockCropper,
    BlockWorkflowRuntime,
    ConsensusBlockSegmenter,
    DocumentFieldCaptureRuntime,
    DocumentRegionPlanner,
    ExpectedFieldProvider,
    FieldWorkflowRuntime,
    LosslessRegionCropper,
    OcrProvider,
    SourceDocumentPreprocessor,
    StructuredDocumentParser,
    TextPostProcessor,
    VisionModelClient,
)
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ExpectedFieldInput,
    PipelineProfile,
)


class VerificationApplicationService:
    # 兼容现有入口，内部只保留薄封装。
    def __init__(self, use_case: VerifyDocumentUseCase) -> None:
        self._use_case = use_case

    @classmethod
    def build_default(
        cls,
        *,
        expected_field_provider: ExpectedFieldProvider | None = None,
        ocr_provider: OcrProvider | None = None,
        block_ocr_provider: OcrProvider | None = None,
        source_document_preprocessor: SourceDocumentPreprocessor | None = None,
        structured_document_parser: StructuredDocumentParser | None = None,
        block_cropper: BlockCropper | None = None,
        text_post_processor: TextPostProcessor | None = None,
        consensus_vision_clients: list[VisionModelClient] | None = None,
        consensus_block_segmenter: ConsensusBlockSegmenter | None = None,
        consensus_judge=None,
        document_region_planner: DocumentRegionPlanner | None = None,
        lossless_region_cropper: LosslessRegionCropper | None = None,
        document_field_capture_runtime: DocumentFieldCaptureRuntime | None = None,
        field_workflow_runtime: FieldWorkflowRuntime | None = None,
        block_workflow_runtime: BlockWorkflowRuntime | None = None,
    ) -> "VerificationApplicationService":
        # 兼容旧调用点，真实装配留在 bootstrap 组合根。
        from backlabel_verify_service.bootstrap.service_builder import (
            build_default_service,
        )

        return build_default_service(
            expected_field_provider=expected_field_provider,
            ocr_provider=ocr_provider,
            block_ocr_provider=block_ocr_provider,
            source_document_preprocessor=source_document_preprocessor,
            structured_document_parser=structured_document_parser,
            block_cropper=block_cropper,
            text_post_processor=text_post_processor,
            consensus_vision_clients=consensus_vision_clients,
            consensus_block_segmenter=consensus_block_segmenter,
            consensus_judge=consensus_judge,
            document_region_planner=document_region_planner,
            lossless_region_cropper=lossless_region_cropper,
            document_field_capture_runtime=document_field_capture_runtime,
            field_workflow_runtime=field_workflow_runtime,
            block_workflow_runtime=block_workflow_runtime,
        )

    @classmethod
    def build_agent_field_eval(
        cls,
        *,
        expected_field_provider: ExpectedFieldProvider | None = None,
        ocr_provider: OcrProvider | None = None,
        block_ocr_provider: OcrProvider | None = None,
        source_document_preprocessor: SourceDocumentPreprocessor | None = None,
        structured_document_parser: StructuredDocumentParser | None = None,
        block_cropper: BlockCropper | None = None,
        text_post_processor: TextPostProcessor | None = None,
        consensus_vision_clients: list[VisionModelClient] | None = None,
        consensus_block_segmenter: ConsensusBlockSegmenter | None = None,
        consensus_judge=None,
        document_region_planner: DocumentRegionPlanner | None = None,
        lossless_region_cropper: LosslessRegionCropper | None = None,
        document_field_capture_runtime: DocumentFieldCaptureRuntime | None = None,
        field_workflow_runtime: FieldWorkflowRuntime | None = None,
        block_workflow_runtime: BlockWorkflowRuntime | None = None,
    ) -> "VerificationApplicationService":
        # 兼容旧调用点，真实装配留在 bootstrap 组合根。
        from backlabel_verify_service.bootstrap.service_builder import (
            build_agent_field_eval_service,
        )

        return build_agent_field_eval_service(
            expected_field_provider=expected_field_provider,
            ocr_provider=ocr_provider,
            block_ocr_provider=block_ocr_provider,
            source_document_preprocessor=source_document_preprocessor,
            structured_document_parser=structured_document_parser,
            block_cropper=block_cropper,
            text_post_processor=text_post_processor,
            consensus_vision_clients=consensus_vision_clients,
            consensus_block_segmenter=consensus_block_segmenter,
            consensus_judge=consensus_judge,
            document_region_planner=document_region_planner,
            lossless_region_cropper=lossless_region_cropper,
            document_field_capture_runtime=document_field_capture_runtime,
            field_workflow_runtime=field_workflow_runtime,
            block_workflow_runtime=block_workflow_runtime,
        )

    async def submit_task(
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
        return await self._use_case.submit(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            pipeline_profile=pipeline_profile,
            template_id=template_id,
            debug=debug,
        )

    async def submit_task_without_dispatch(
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
        # 真实样本专项测试需要可控地同步等待任务完成，这里暴露无调度提交入口。
        return await self._use_case.submit_without_dispatch(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            pipeline_profile=pipeline_profile,
            template_id=template_id,
            debug=debug,
        )

    async def submit_transcription_task(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        return await self._use_case.submit_transcription(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            template_id=template_id,
            debug=debug,
        )

    async def submit_verification_task(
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
        return await self._use_case.submit_verification(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            expected_fields=expected_fields,
            expected_full_text=expected_full_text,
            layout_evidence_bytes=layout_evidence_bytes,
            document_id=document_id,
            template_id=template_id,
            debug=debug,
        )

    async def submit_consensus_transcription_task(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
        ) -> VerificationTask:
        return await self._use_case.submit_consensus_transcription(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            template_id=template_id,
            debug=debug,
        )

    async def submit_agent_verification_task(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        expected_fields: list[ExpectedFieldInput],
        document_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        return await self._use_case.submit_agent_verification(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            expected_fields=expected_fields,
            document_id=document_id,
            debug=debug,
        )

    async def submit_agent_block_verification_task(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None,
        expected_fields: list[ExpectedFieldInput],
        document_id: str | None,
        debug: bool,
    ) -> VerificationTask:
        return await self._use_case.submit_agent_block_verification(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            expected_fields=expected_fields,
            document_id=document_id,
            debug=debug,
        )

    async def run_task(self, task_id: str) -> None:
        await self._use_case.run(task_id)

    async def get_task(self, task_id: str) -> VerificationTask | None:
        return await self._use_case.get_task(task_id)

    async def list_artifacts(self, task_id: str) -> list[ArtifactReference]:
        return await self._use_case.list_artifacts(task_id)

    async def get_artifact_content(self, task_id: str, artifact_id: str):
        return await self._use_case.get_artifact_content(task_id, artifact_id)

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
        return await self._use_case.run_verification_benchmark(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            template_id=template_id,
            pipeline_profiles=pipeline_profiles,
            debug=debug,
        )

    def list_pipeline_capabilities(self) -> list[dict[str, object]]:
        return self._use_case.list_pipeline_capabilities()

    def render_metrics(self) -> str:
        return self._use_case.telemetry_recorder.render_metrics()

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
        return await self._use_case.run_benchmark(
            filename=filename,
            file_bytes=file_bytes,
            content_type=content_type,
            document_id=document_id,
            pipeline_profiles=pipeline_profiles,
            debug=debug,
        )
