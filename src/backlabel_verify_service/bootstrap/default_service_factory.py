from __future__ import annotations

from pathlib import Path

from backlabel_verify_service.application.agent_block_verification_use_cases import AgentBlockOrchestratorUseCase
from backlabel_verify_service.application.block_verification_input_assembler import BlockVerificationInputAssembler
from backlabel_verify_service.application.agent_verification_use_cases import AgentOrchestratorUseCase
from backlabel_verify_service.application.chunk_decision_service import ChunkDecisionService
from backlabel_verify_service.application.field_decision_service import FieldDecisionService
from backlabel_verify_service.application.provider_fanout_service import ProviderFanoutService
from backlabel_verify_service.application.pipeline_registry import PipelineRegistry
from backlabel_verify_service.application.ports import (
    BlockCropper,
    BlockWorkflowRuntime,
    ConsensusBlockSegmenter,
    ExpectedFieldProvider,
    FieldWorkflowRuntime,
    LosslessRegionCropper,
    OcrProvider,
    RegionDetector,
    StructuredDocumentParser,
    SourceDocumentPreprocessor,
    TextPostProcessor,
    VisionModelClient,
)
from backlabel_verify_service.application.consensus_use_cases import ConsensusTranscribeDocumentUseCase
from backlabel_verify_service.application.repository import InMemoryTaskRepository
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.data.agent_env_loader import AgentEnvLoader
from backlabel_verify_service.data.agent_provider_registry import AgentOcrProviderRegistry
from backlabel_verify_service.data.artifact_store import InMemoryArtifactContentStore, InMemoryArtifactIndexRepository
from backlabel_verify_service.data.block_split_executor import PillowBlockSplitExecutor
from backlabel_verify_service.data.consensus_judge import ConsensusJudge
from backlabel_verify_service.data.consensus_provider_registry import ConsensusVisionProviderRegistry
from backlabel_verify_service.data.expected_field_provider import MockExpectedFieldProvider
from backlabel_verify_service.data.heuristic_label_block_segmenter import HeuristicLabelBlockSegmenter
from backlabel_verify_service.data.job_dispatcher import InMemoryJobDispatcher
from backlabel_verify_service.data.lossless_region_cropper import PillowLosslessRegionCropper
from backlabel_verify_service.data.region_detector_factory import build_region_detector
from backlabel_verify_service.data.openai_block_agents_runtime import BlockAgentRuntimeFactory
from backlabel_verify_service.data.openai_agents_runtime import AgentRuntimeFactory
from backlabel_verify_service.data.paddle_ocr_provider import PaddleOcrProvider
from backlabel_verify_service.data.prompt_registry import FilePromptRegistry
from backlabel_verify_service.data.source_document_preprocessor import ResvgSourceDocumentPreprocessor
from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder
from backlabel_verify_service.application.task_log_manager import JsonlTaskLogManagerFactory


def build_default_verify_use_case(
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
    consensus_judge: ConsensusJudge | None = None,
    region_detector: RegionDetector | None = None,
    lossless_region_cropper: LosslessRegionCropper | None = None,
    field_workflow_runtime: FieldWorkflowRuntime | None = None,
    block_workflow_runtime: BlockWorkflowRuntime | None = None,
    enable_agent_field_runtime: bool = False,
) -> VerifyDocumentUseCase:
    AgentEnvLoader(repo_root=Path.cwd()).load()
    repository = InMemoryTaskRepository()
    artifact_index_repository = InMemoryArtifactIndexRepository()
    artifact_content_store = InMemoryArtifactContentStore()
    job_dispatcher = InMemoryJobDispatcher()
    telemetry_recorder = InMemoryTelemetryRecorder()
    resolved_expected_field_provider = expected_field_provider or MockExpectedFieldProvider()
    resolved_source_document_preprocessor = source_document_preprocessor or ResvgSourceDocumentPreprocessor()
    prompt_registry = FilePromptRegistry()
    block_agent_runtime_factory = BlockAgentRuntimeFactory(prompt_registry=prompt_registry)
    provider_fanout_service = ProviderFanoutService()
    block_referee_gateway = block_agent_runtime_factory.build_referee_gateway()
    chunk_decision_service = ChunkDecisionService(referee_gateway=block_referee_gateway)
    agent_ocr_clients = AgentOcrProviderRegistry().list_clients()
    agent_verify_document_use_case = None
    if enable_agent_field_runtime or field_workflow_runtime is not None:
        resolved_lossless_region_cropper = lossless_region_cropper or PillowLosslessRegionCropper()
        resolved_region_detector = region_detector or build_region_detector(
            system_prompt=prompt_registry.render("field_locator")
        )
        agent_runtime_factory = AgentRuntimeFactory(prompt_registry=prompt_registry)
        referee_gateway = agent_runtime_factory.build_referee_gateway()
        field_decision_service = FieldDecisionService(referee_gateway=referee_gateway)
        resolved_field_workflow_runtime = field_workflow_runtime or agent_runtime_factory.build_field_workflow_runtime(
            region_detector=resolved_region_detector,
            lossless_region_cropper=resolved_lossless_region_cropper,
            providers=agent_ocr_clients,
            provider_fanout_service=provider_fanout_service,
            field_decision_service=field_decision_service,
        )
        agent_verify_document_use_case = AgentOrchestratorUseCase(
            source_document_preprocessor=resolved_source_document_preprocessor,
            prompt_registry=prompt_registry,
            field_workflow_runtime=resolved_field_workflow_runtime,
        )
    resolved_block_workflow_runtime = block_workflow_runtime or block_agent_runtime_factory.build_block_workflow_runtime(
        block_split_executor=PillowBlockSplitExecutor(artifact_content_store=artifact_content_store),
        artifact_content_store=artifact_content_store,
        providers=agent_ocr_clients,
        provider_fanout_service=provider_fanout_service,
        chunk_decision_service=chunk_decision_service,
    )
    resolved_consensus_seed_ocr_provider = ocr_provider or PaddleOcrProvider()
    consensus_transcribe_document_use_case = ConsensusTranscribeDocumentUseCase(
        source_document_preprocessor=resolved_source_document_preprocessor,
        ocr_provider=resolved_consensus_seed_ocr_provider,
        block_segmenter=consensus_block_segmenter or HeuristicLabelBlockSegmenter(),
        vision_clients=(consensus_vision_clients or ConsensusVisionProviderRegistry().list_clients()),
        consensus_judge=consensus_judge or ConsensusJudge(),
        provider_fanout_service=provider_fanout_service,
    )
    agent_block_verify_document_use_case = AgentBlockOrchestratorUseCase(
        source_document_preprocessor=resolved_source_document_preprocessor,
        prompt_registry=prompt_registry,
        block_workflow_runtime=resolved_block_workflow_runtime,
        block_verification_input_assembler=BlockVerificationInputAssembler(),
        task_log_manager_factory=JsonlTaskLogManagerFactory(),
    )
    use_case = VerifyDocumentUseCase(
        task_repository=repository,
        expected_field_provider=resolved_expected_field_provider,
        source_document_preprocessor=resolved_source_document_preprocessor,
        structured_document_parser=structured_document_parser,
        # 默认生产装配只暴露正式 block-vlm 能力，不再挂旧 OCR runner。
        pipeline_registry=PipelineRegistry(runners=[]),
        artifact_index_repository=artifact_index_repository,
        artifact_content_store=artifact_content_store,
        job_dispatcher=job_dispatcher,
        telemetry_recorder=telemetry_recorder,
        transcribe_document_use_case=None,
        verify_transcription_use_case=None,
        consensus_transcribe_document_use_case=consensus_transcribe_document_use_case,
        agent_verify_document_use_case=agent_verify_document_use_case,
        agent_block_verify_document_use_case=agent_block_verify_document_use_case,
        extra_pipeline_capabilities=[
            {
                "pipelineProfile": "agent_block_vlm",
                "providers": [client.provider_name for client in agent_ocr_clients],
            }
        ],
    )
    job_dispatcher.bind_handler(use_case.run)
    return use_case
