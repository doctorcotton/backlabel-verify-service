from __future__ import annotations

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.application.pipeline_registry import PipelineRegistry
from backlabel_verify_service.application.ports import (
    BlockCropper,
    ExpectedFieldProvider,
    OcrProvider,
    StructuredDocumentParser,
    SourceDocumentPreprocessor,
    TextPostProcessor,
)
from backlabel_verify_service.application.repository import InMemoryTaskRepository
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.data.adaptive_block_ocr_provider import AdaptiveBlockOcrProvider
from backlabel_verify_service.data.artifact_store import InMemoryArtifactContentStore, InMemoryArtifactIndexRepository
from backlabel_verify_service.data.block_cropper import PillowBlockCropper
from backlabel_verify_service.data.expected_field_provider import MockExpectedFieldProvider
from backlabel_verify_service.data.job_dispatcher import InMemoryJobDispatcher
from backlabel_verify_service.data.layout_aware_ocr_provider import LayoutAwareOcrProvider
from backlabel_verify_service.data.mineru_structured_document_parser import MineruStructuredDocumentParser
from backlabel_verify_service.data.paddle_ocr_provider import PaddleOcrProvider
from backlabel_verify_service.data.pipeline_runners import MockVlmOnlyRunner, PaddleOcrOnlyRunner, PaddleOcrThenLlmRunner
from backlabel_verify_service.data.source_document_preprocessor import ResvgSourceDocumentPreprocessor
from backlabel_verify_service.data.svg_contract_ocr_provider import SvgContractAwareOcrProvider
from backlabel_verify_service.data.text_post_processors import MockTextPostProcessor
from backlabel_verify_service.domain.models import ArtifactReference, PipelineProfile
from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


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
    ) -> "VerificationApplicationService":
        repository = InMemoryTaskRepository()
        artifact_index_repository = InMemoryArtifactIndexRepository()
        artifact_content_store = InMemoryArtifactContentStore()
        job_dispatcher = InMemoryJobDispatcher()
        telemetry_recorder = InMemoryTelemetryRecorder()
        # 默认仍使用内置字段提供器；测试或本地专项验证可注入自定义实现。
        resolved_expected_field_provider = expected_field_provider or MockExpectedFieldProvider()
        if ocr_provider is not None:
            resolved_ocr_provider = ocr_provider
        else:
            # 默认纯视觉链路先做轻量版面增强；只有命中 SVG 文本契约时才走结构化捷径。
            base_page_ocr_provider = PaddleOcrProvider()
            resolved_ocr_provider = SvgContractAwareOcrProvider(
                fallback_ocr_provider=LayoutAwareOcrProvider(
                    fallback_ocr_provider=base_page_ocr_provider
                ),
            )
        if block_ocr_provider is not None:
            resolved_block_ocr_provider = block_ocr_provider
        elif ocr_provider is not None:
            # 调测试或手动注入自定义 OCR provider 时，块级 fallback 默认复用同一个 provider。
            resolved_block_ocr_provider = resolved_ocr_provider
        else:
            # PDF 块级 fallback 额外尝试增强图与分段重构，避免窄字长文被条码和装饰区干扰。
            resolved_block_ocr_provider = AdaptiveBlockOcrProvider(
                base_ocr_provider=PaddleOcrProvider()
            )
        resolved_source_document_preprocessor = source_document_preprocessor or ResvgSourceDocumentPreprocessor()
        resolved_structured_document_parser = structured_document_parser or MineruStructuredDocumentParser()
        resolved_block_cropper = block_cropper or PillowBlockCropper()
        resolved_text_post_processor = text_post_processor or MockTextPostProcessor()
        use_case = VerifyDocumentUseCase(
            task_repository=repository,
            expected_field_provider=resolved_expected_field_provider,
            source_document_preprocessor=resolved_source_document_preprocessor,
            structured_document_parser=resolved_structured_document_parser,
            pipeline_registry=PipelineRegistry(
                runners=[
                    PaddleOcrOnlyRunner(
                        ocr_provider=resolved_ocr_provider,
                        block_cropper=resolved_block_cropper,
                        block_ocr_provider=resolved_block_ocr_provider,
                    ),
                    MockVlmOnlyRunner(),
                    PaddleOcrThenLlmRunner(
                        ocr_provider=resolved_ocr_provider,
                        block_cropper=resolved_block_cropper,
                        block_ocr_provider=resolved_block_ocr_provider,
                        text_post_processor=resolved_text_post_processor,
                    ),
                ]
            ),
            artifact_index_repository=artifact_index_repository,
            artifact_content_store=artifact_content_store,
            job_dispatcher=job_dispatcher,
            telemetry_recorder=telemetry_recorder,
        )
        job_dispatcher.bind_handler(use_case.run)
        return cls(use_case=use_case)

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

    async def run_task(self, task_id: str) -> None:
        await self._use_case.run(task_id)

    async def get_task(self, task_id: str) -> VerificationTask | None:
        return await self._use_case.get_task(task_id)

    async def list_artifacts(self, task_id: str) -> list[ArtifactReference]:
        return await self._use_case.list_artifacts(task_id)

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
