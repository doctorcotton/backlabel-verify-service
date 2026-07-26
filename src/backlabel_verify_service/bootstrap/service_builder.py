from __future__ import annotations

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
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.bootstrap.default_service_factory import (
    build_default_verify_use_case,
)
from backlabel_verify_service.data.agent_runtime_settings import AgentRuntimeSettings


def build_default_service(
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
    agent_runtime_settings: AgentRuntimeSettings | None = None,
    agent_ocr_clients: list[VisionModelClient] | None = None,
) -> VerificationApplicationService:
    return VerificationApplicationService(
        use_case=build_default_verify_use_case(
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
            agent_runtime_settings=agent_runtime_settings,
            agent_ocr_clients=agent_ocr_clients,
            # benchmark compare 需要字段级 agent 链路可用，但正式能力面仍只公开 block-vlm。
            enable_agent_field_runtime=True,
        )
    )


def build_agent_field_eval_service(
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
    agent_runtime_settings: AgentRuntimeSettings | None = None,
    agent_ocr_clients: list[VisionModelClient] | None = None,
) -> VerificationApplicationService:
    # 仅评测/专项测试显式开启字段级 agent_vlm_only 运行时，避免默认装配继续背两套主链。
    return VerificationApplicationService(
        use_case=build_default_verify_use_case(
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
            agent_runtime_settings=agent_runtime_settings,
            agent_ocr_clients=agent_ocr_clients,
            enable_agent_field_runtime=True,
        )
    )
