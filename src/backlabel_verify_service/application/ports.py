from __future__ import annotations

from datetime import datetime
from typing import Protocol

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    BlockAgentExecution,
    BlockPlan,
    BlockImageRef,
    ChunkOcrMatrix,
    ChunkRefereeDecision,
    CandidateOcrMatrix,
    CroppedBlockImage,
    DocumentConsensusBlock,
    DocumentBlock,
    FieldAgentExecution,
    FieldDecisionOutcome,
    GlyphRefineResult,
    GlyphWindow,
    LosslessCropResult,
    ParsedDocument,
    PlannedChunk,
    PreparedSourceDocument,
    PromptManifestEntry,
    ProviderRegionOcrResult,
    RefereeDecision,
    RegionCandidate,
    SplitChunkArtifact,
    TaskStatus,
    VerificationTask,
    VisionModelRequest,
    VisionModelResponse,
)
from backlabel_verify_service.application.pipeline_registry import PipelineContext, PipelineRunResult
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
    BoundingBox,
    ExpectedField,
    OcrProviderResult,
    PipelineProfile,
    RecognizedTextLine,
    TextPostProcessResult,
)


class TaskRepository(Protocol):
    async def save_task(self, task: VerificationTask) -> None: ...
    async def get_task(self, task_id: str) -> VerificationTask | None: ...
    async def update_task(self, task: VerificationTask) -> None: ...
    async def claim_task(
        self,
        task_id: str,
        *,
        from_statuses: tuple[TaskStatus, ...],
        started_at: datetime,
    ) -> VerificationTask | None: ...


class ExpectedFieldProvider(Protocol):
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]: ...


class SourceDocumentPreprocessError(RuntimeError):
    pass


class StructuredDocumentParseError(RuntimeError):
    pass


class BlockCropError(RuntimeError):
    pass


class SourceDocumentPreprocessor(Protocol):
    async def preprocess(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> PreparedSourceDocument: ...


class StructuredDocumentParser(Protocol):
    async def parse(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> ParsedDocument: ...


class ArtifactIndexRepository(Protocol):
    async def save_reference(self, task_id: str, artifact: ArtifactReference) -> None: ...
    async def list_by_task(self, task_id: str) -> list[ArtifactReference]: ...
    async def get_by_id(self, artifact_id: str) -> ArtifactReference | None: ...


class ArtifactContentStore(Protocol):
    async def put_bytes(self, *, task_id: str, artifact_id: str, content: bytes, content_type: str) -> ArtifactStoragePointer: ...
    async def get_bytes(self, storage_key: str) -> bytes | None: ...


class JobDispatcher(Protocol):
    async def dispatch(self, task_id: str) -> None: ...


class OcrProvider(Protocol):
    provider_name: str
    model_profile: str

    async def recognize(self, context: PipelineContext) -> OcrProviderResult: ...


class BlockCropper(Protocol):
    provider_name: str

    async def crop(
        self,
        *,
        page_image: BlockImageRef,
        block: DocumentBlock,
    ) -> CroppedBlockImage: ...


class TextPostProcessor(Protocol):
    provider_name: str

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult: ...


class RegionDetector(Protocol):
    provider_name: str

    async def detect(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
        attempt_index: int,
    ) -> list[RegionCandidate]: ...


class LosslessRegionCropper(Protocol):
    provider_name: str

    async def crop(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        candidate: RegionCandidate,
    ) -> LosslessCropResult: ...


class BlockSplitExecutor(Protocol):
    provider_name: str

    async def split(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        block_plan: BlockPlan,
        task_id: str,
        trace_id: str,
    ) -> list[SplitChunkArtifact]: ...


class VisionModelClient(Protocol):
    provider_name: str

    async def generate_json(self, request: VisionModelRequest) -> VisionModelResponse: ...


class GlyphWindowLocalizer(Protocol):
    provider_name: str

    async def localize(
        self,
        *,
        text: str,
        image_bytes: bytes,
        image_mime_type: str,
        target_indexes: list[int],
        padding_px: int,
    ) -> list[GlyphWindow]: ...


class GlyphPixelRefiner(Protocol):
    provider_name: str

    async def refine(
        self,
        *,
        field_key: str,
        glyph_window: GlyphWindow,
        candidate_chars: list[str],
        trace_id: str,
        provider_name: str,
    ) -> GlyphRefineResult: ...


class ConsensusBlockSegmenter(Protocol):
    async def segment(
        self,
        *,
        recognized_lines: list[RecognizedTextLine],
    ) -> list[DocumentConsensusBlock]: ...


class ConsensusJudge(Protocol):
    def normalize_text(self, value: str) -> str: ...
    def decide(self, *, block_id: str, candidates: list[object]) -> object: ...


class FieldWorkflowRuntime(Protocol):
    async def run_field(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution: ...


class BlockWorkflowRuntime(Protocol):
    async def run_document(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        task_id: str,
        trace_id: str,
        debug: bool,
    ) -> BlockAgentExecution: ...


class RefereeAgentGateway(Protocol):
    async def decide(
        self,
        *,
        field_plan: AgentFieldPlan,
        candidate_matrices: list[CandidateOcrMatrix],
        trace_id: str,
    ) -> RefereeDecision: ...


class ChunkRefereeGateway(Protocol):
    async def decide(
        self,
        *,
        chunk: SplitChunkArtifact,
        provider_results: list[ProviderRegionOcrResult],
        trace_id: str,
    ) -> ChunkRefereeDecision: ...


class PromptRegistry(Protocol):
    def get(self, prompt_name: str) -> PromptManifestEntry: ...
    def render(self, prompt_name: str) -> str: ...
    def build_manifest(self, prompt_names: list[str]) -> list[PromptManifestEntry]: ...


class PipelineRunner(Protocol):
    profile: PipelineProfile
    providers: list[str]

    async def run(self, context: PipelineContext) -> PipelineRunResult: ...


class TelemetryRecorder(Protocol):
    def record_event(self, name: str, **payload: object) -> None: ...
    def record_task_queued(self, *, pipeline_profile: str, status: str) -> None: ...
    def record_task_finished(self, *, pipeline_profile: str, status: str, total_duration_ms: float) -> None: ...
    def record_provider_stage(
        self,
        *,
        trace_id: str,
        task_id: str,
        pipeline_profile: str,
        provider_name: str,
        stage_name: str,
        status: str,
        duration_ms: float,
    ) -> None: ...
    def record_artifact_stored(
        self,
        *,
        trace_id: str,
        task_id: str,
        pipeline_profile: str,
        provider_name: str,
        stage_name: str,
        content_type: str,
        content_length: int,
    ) -> None: ...
    def render_metrics(self) -> str: ...


class TaskLogManager(Protocol):
    def record(
        self,
        *,
        stage_name: str,
        event_name: str,
        status: str,
        payload: dict[str, object] | None = None,
        chunk_id: str | None = None,
        provider_name: str | None = None,
    ) -> None: ...

    def build_artifact(self) -> bytes: ...


class TaskLogManagerFactory(Protocol):
    def create(
        self,
        *,
        task_id: str,
        trace_id: str,
        pipeline_profile: str,
    ) -> TaskLogManager: ...
