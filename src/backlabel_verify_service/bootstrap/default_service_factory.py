from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import PipelineRegistry
from backlabel_verify_service.application.ports import (
    BlockCropper,
    ExpectedFieldProvider,
    OcrProvider,
    StructuredDocumentParser,
    SourceDocumentPreprocessor,
    TextPostProcessor,
)
from backlabel_verify_service.application.transcription_use_cases import (
    TranscribeDocumentUseCase,
    VerifyTranscriptionUseCase,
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
from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


def build_default_verify_use_case(
    *,
    expected_field_provider: ExpectedFieldProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    block_ocr_provider: OcrProvider | None = None,
    source_document_preprocessor: SourceDocumentPreprocessor | None = None,
    structured_document_parser: StructuredDocumentParser | None = None,
    block_cropper: BlockCropper | None = None,
    text_post_processor: TextPostProcessor | None = None,
) -> VerifyDocumentUseCase:
    repository = InMemoryTaskRepository()
    artifact_index_repository = InMemoryArtifactIndexRepository()
    artifact_content_store = InMemoryArtifactContentStore()
    job_dispatcher = InMemoryJobDispatcher()
    telemetry_recorder = InMemoryTelemetryRecorder()
    resolved_expected_field_provider = expected_field_provider or MockExpectedFieldProvider()
    if ocr_provider is not None:
        resolved_ocr_provider = ocr_provider
    else:
        base_page_ocr_provider = PaddleOcrProvider()
        resolved_ocr_provider = SvgContractAwareOcrProvider(
            fallback_ocr_provider=LayoutAwareOcrProvider(
                fallback_ocr_provider=base_page_ocr_provider
            ),
        )
    if block_ocr_provider is not None:
        resolved_block_ocr_provider = block_ocr_provider
    elif ocr_provider is not None:
        resolved_block_ocr_provider = resolved_ocr_provider
    else:
        resolved_block_ocr_provider = AdaptiveBlockOcrProvider(
            base_ocr_provider=PaddleOcrProvider()
        )
    resolved_source_document_preprocessor = source_document_preprocessor or ResvgSourceDocumentPreprocessor()
    resolved_structured_document_parser = structured_document_parser or MineruStructuredDocumentParser()
    resolved_block_cropper = block_cropper or PillowBlockCropper()
    resolved_text_post_processor = text_post_processor or MockTextPostProcessor()
    transcribe_document_use_case = TranscribeDocumentUseCase(
        source_document_preprocessor=resolved_source_document_preprocessor,
        ocr_provider=resolved_ocr_provider,
        structured_document_parser=resolved_structured_document_parser,
        block_cropper=resolved_block_cropper,
        block_ocr_provider=resolved_block_ocr_provider,
    )
    verify_transcription_use_case = VerifyTranscriptionUseCase(
        text_post_processor=resolved_text_post_processor,
    )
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
        transcribe_document_use_case=transcribe_document_use_case,
        verify_transcription_use_case=verify_transcription_use_case,
    )
    job_dispatcher.bind_handler(use_case.run)
    return use_case
