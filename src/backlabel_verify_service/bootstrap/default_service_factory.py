from __future__ import annotations

from pathlib import Path

from backlabel_verify_service.application.agent_block_verification_use_cases import (
    AgentBlockOrchestratorUseCase,
)
from backlabel_verify_service.application.agent_verification_use_cases import (
    AgentOrchestratorUseCase,
)
from backlabel_verify_service.application.block_verification_input_assembler import (
    BlockVerificationInputAssembler,
)
from backlabel_verify_service.application.chunk_decision_service import (
    ChunkDecisionService,
)
from backlabel_verify_service.application.consensus_use_cases import (
    ConsensusTranscribeDocumentUseCase,
)
from backlabel_verify_service.application.field_decision_service import (
    FieldDecisionService,
)
from backlabel_verify_service.application.pipeline_registry import PipelineRegistry
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    ArtifactIndexRepository,
    BlockCropper,
    BlockWorkflowRuntime,
    ConsensusBlockSegmenter,
    DocumentFieldCaptureRuntime,
    DocumentRegionPlanner,
    ExpectedFieldProvider,
    FieldWorkflowRuntime,
    JobDispatcher,
    LosslessRegionCropper,
    OcrProvider,
    PiModelTurnLease,
    SourceDocumentPreprocessor,
    StructuredDocumentParser,
    TaskRepository,
    TelemetryRecorder,
    TextPostProcessor,
    VisionModelClient,
)
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutService,
)
from backlabel_verify_service.application.task_log_manager import (
    JsonlTaskLogManagerFactory,
)
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.data.agent_block_runtime_router import (
    AgentBlockRuntimeRouter,
)
from backlabel_verify_service.data.agent_env_config import (
    backlabel_max_concurrent_tasks,
    backlabel_max_pending_tasks,
)
from backlabel_verify_service.data.agent_env_loader import AgentEnvLoader
from backlabel_verify_service.data.agent_provider_registry import (
    AgentOcrProviderRegistry,
)
from backlabel_verify_service.data.agent_runtime_factory import AgentRuntimeFactory
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentRuntimeSettings,
    load_agent_runtime_settings,
)
from backlabel_verify_service.data.artifact_store import (
    InMemoryArtifactContentStore,
    InMemoryArtifactIndexRepository,
)
from backlabel_verify_service.data.block_split_executor import PillowBlockSplitExecutor
from backlabel_verify_service.data.consensus_judge import ConsensusJudge
from backlabel_verify_service.data.consensus_provider_registry import (
    ConsensusVisionProviderRegistry,
)
from backlabel_verify_service.data.document_region_planner_factory import (
    build_document_region_planner,
)
from backlabel_verify_service.data.expected_field_provider import (
    MockExpectedFieldProvider,
)
from backlabel_verify_service.data.full_image_block_seed_provider import (
    FullImageBlockSeedProvider,
)
from backlabel_verify_service.data.full_image_document_capture_runtime import (
    FullImageDocumentCaptureRuntime,
)
from backlabel_verify_service.data.glyph_dictionary import (
    load_glyph_dictionary_from_env,
)
from backlabel_verify_service.data.heuristic_label_block_segmenter import (
    HeuristicLabelBlockSegmenter,
)
from backlabel_verify_service.data.job_dispatcher import InMemoryJobDispatcher
from backlabel_verify_service.data.lossless_region_cropper import (
    PillowLosslessRegionCropper,
)
from backlabel_verify_service.data.openai_block_agents_runtime import (
    BlockAgentRuntimeFactory,
)
from backlabel_verify_service.data.pi_agent_block_runtime import (
    PiAgentBlockWorkflowRuntime,
)
from backlabel_verify_service.data.pi_runtime_settings import (
    StableAgentRuntimeSelector,
    load_pi_runtime_settings,
)
from backlabel_verify_service.data.prompt_registry import FilePromptRegistry
from backlabel_verify_service.data.source_document_preprocessor import (
    ResvgSourceDocumentPreprocessor,
)
from backlabel_verify_service.data.task_repository import InMemoryTaskRepository
from backlabel_verify_service.data.visual_evidence_service import (
    OutlineStructureVisualEvidenceService,
)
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
    consensus_vision_clients: list[VisionModelClient] | None = None,
    consensus_block_segmenter: ConsensusBlockSegmenter | None = None,
    consensus_judge: ConsensusJudge | None = None,
    document_region_planner: DocumentRegionPlanner | None = None,
    lossless_region_cropper: LosslessRegionCropper | None = None,
    document_field_capture_runtime: DocumentFieldCaptureRuntime | None = None,
    field_workflow_runtime: FieldWorkflowRuntime | None = None,
    block_workflow_runtime: BlockWorkflowRuntime | None = None,
    agent_runtime_settings: AgentRuntimeSettings | None = None,
    agent_ocr_clients: list[VisionModelClient] | None = None,
    task_repository: TaskRepository | None = None,
    artifact_index_repository: ArtifactIndexRepository | None = None,
    artifact_content_store: ArtifactContentStore | None = None,
    job_dispatcher: JobDispatcher | None = None,
    telemetry_recorder: TelemetryRecorder | None = None,
    enable_agent_field_runtime: bool = False,
    load_repo_agent_env: bool = True,
    pi_model_turn_lease: PiModelTurnLease | None = None,
) -> VerifyDocumentUseCase:
    if load_repo_agent_env:
        AgentEnvLoader(repo_root=Path.cwd()).load()
    resolved_agent_runtime_settings = agent_runtime_settings or load_agent_runtime_settings()
    pi_runtime_settings = load_pi_runtime_settings()
    agent_runtime_selector = StableAgentRuntimeSelector(pi_runtime_settings)
    resolved_repository = task_repository or InMemoryTaskRepository()
    resolved_artifact_index_repository = (
        artifact_index_repository or InMemoryArtifactIndexRepository()
    )
    resolved_artifact_content_store = artifact_content_store or InMemoryArtifactContentStore()
    resolved_job_dispatcher = job_dispatcher or InMemoryJobDispatcher(
        max_concurrent_tasks=backlabel_max_concurrent_tasks(),
        max_pending_tasks=backlabel_max_pending_tasks(),
    )
    resolved_telemetry_recorder = telemetry_recorder or InMemoryTelemetryRecorder()
    resolved_expected_field_provider = expected_field_provider or MockExpectedFieldProvider()
    resolved_source_document_preprocessor = source_document_preprocessor or ResvgSourceDocumentPreprocessor()
    prompt_registry = FilePromptRegistry()
    block_agent_runtime_factory = BlockAgentRuntimeFactory(
        prompt_registry=prompt_registry,
        settings=resolved_agent_runtime_settings,
    )
    provider_fanout_service = ProviderFanoutService()
    block_referee_gateway = block_agent_runtime_factory.build_referee_gateway()
    chunk_decision_service = ChunkDecisionService(referee_gateway=block_referee_gateway)
    resolved_agent_ocr_clients = agent_ocr_clients or AgentOcrProviderRegistry(
        settings=resolved_agent_runtime_settings
    ).list_clients()
    agent_verify_document_use_case = None
    if enable_agent_field_runtime or field_workflow_runtime is not None:
        resolved_lossless_region_cropper = lossless_region_cropper or PillowLosslessRegionCropper()
        resolved_document_region_planner = document_region_planner or build_document_region_planner(
            system_prompt=prompt_registry.render("document_field_capture"),
            model_config=resolved_agent_runtime_settings.locator,
        )
        agent_runtime_factory = AgentRuntimeFactory(
            prompt_registry=prompt_registry,
            settings=resolved_agent_runtime_settings,
        )
        referee_gateway = agent_runtime_factory.build_referee_gateway()
        field_decision_service = FieldDecisionService(referee_gateway=referee_gateway)
        resolved_document_field_capture_runtime = document_field_capture_runtime or (
            FullImageDocumentCaptureRuntime()
            if field_workflow_runtime is not None
            else agent_runtime_factory.build_document_field_capture_runtime(
                document_region_planner=resolved_document_region_planner,
                lossless_region_cropper=resolved_lossless_region_cropper,
            )
        )
        resolved_field_workflow_runtime = field_workflow_runtime or agent_runtime_factory.build_field_workflow_runtime(
            providers=resolved_agent_ocr_clients,
            provider_fanout_service=provider_fanout_service,
            field_decision_service=field_decision_service,
        )
        agent_verify_document_use_case = AgentOrchestratorUseCase(
            source_document_preprocessor=resolved_source_document_preprocessor,
            prompt_registry=prompt_registry,
            document_field_capture_runtime=resolved_document_field_capture_runtime,
            field_workflow_runtime=resolved_field_workflow_runtime,
        )
    block_split_executor = PillowBlockSplitExecutor(
        artifact_content_store=resolved_artifact_content_store
    )
    if block_workflow_runtime is not None:
        resolved_block_workflow_runtime = block_workflow_runtime
    else:
        openai_block_runtime = (
            block_agent_runtime_factory.build_block_workflow_runtime(
                block_split_executor=block_split_executor,
                artifact_content_store=resolved_artifact_content_store,
                providers=resolved_agent_ocr_clients,
                provider_fanout_service=provider_fanout_service,
                chunk_decision_service=chunk_decision_service,
            )
        )
        pi_block_runtime = PiAgentBlockWorkflowRuntime(
            settings=pi_runtime_settings,
            manager_model=resolved_agent_runtime_settings.manager,
            prompt_registry=prompt_registry,
            block_split_executor=block_split_executor,
            artifact_content_store=resolved_artifact_content_store,
            providers=resolved_agent_ocr_clients,
            provider_fanout_service=provider_fanout_service,
            chunk_decision_service=chunk_decision_service,
            model_turn_lease=pi_model_turn_lease,
            telemetry_recorder=resolved_telemetry_recorder,
        )
        resolved_block_workflow_runtime = AgentBlockRuntimeRouter(
            openai_runtime=openai_block_runtime,
            pi_runtime=pi_block_runtime,
        )
    resolved_consensus_seed_provider = ocr_provider or FullImageBlockSeedProvider()
    consensus_transcribe_document_use_case = ConsensusTranscribeDocumentUseCase(
        source_document_preprocessor=resolved_source_document_preprocessor,
        ocr_provider=resolved_consensus_seed_provider,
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
        # 配置过字典却无法读取时必须启动失败，避免静默降级为错误放行。
        visual_evidence_service=OutlineStructureVisualEvidenceService(load_glyph_dictionary_from_env()),
    )
    use_case = VerifyDocumentUseCase(
        task_repository=resolved_repository,
        expected_field_provider=resolved_expected_field_provider,
        source_document_preprocessor=resolved_source_document_preprocessor,
        structured_document_parser=structured_document_parser,
        # 默认生产装配只暴露正式 block-vlm 能力，不再挂旧 OCR runner。
        pipeline_registry=PipelineRegistry(runners=[]),
        artifact_index_repository=resolved_artifact_index_repository,
        artifact_content_store=resolved_artifact_content_store,
        job_dispatcher=resolved_job_dispatcher,
        telemetry_recorder=resolved_telemetry_recorder,
        transcribe_document_use_case=None,
        verify_transcription_use_case=None,
        consensus_transcribe_document_use_case=consensus_transcribe_document_use_case,
        agent_verify_document_use_case=agent_verify_document_use_case,
        agent_block_verify_document_use_case=agent_block_verify_document_use_case,
        extra_pipeline_capabilities=[
            {
                "pipelineProfile": "agent_block_vlm",
                "providers": [
                    {
                        "name": client.provider_name,
                        "tier": getattr(client, "tier", "primary" if index == 0 else "secondary"),
                        "priority": getattr(client, "priority", index),
                        "maxConcurrency": getattr(client, "max_concurrency", 1),
                        "maxImageSide": getattr(client, "max_image_side", None),
                        "supportsImageDetail": getattr(client, "supports_image_detail", None),
                        "structuredOutputMode": getattr(client, "structured_output_mode", None),
                    }
                    for index, client in enumerate(resolved_agent_ocr_clients)
                ],
            }
        ],
        agent_runtime_selector=agent_runtime_selector,
    )
    resolved_job_dispatcher.bind_handler(use_case.run)
    return use_case
