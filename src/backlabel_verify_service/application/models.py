from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256

from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
    BoundingBox,
    ConsensusStatus,
    ConsensusTranscriptionResult,
    ExpectedFieldInput,
    FieldVerificationResult,
    PipelineProfile,
    RecognizedTextLine,
    TranscriptionResult,
    VerificationError,
    VerificationReport,
    VerificationResult,
)


class TaskStatus(StrEnum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class TaskKind(StrEnum):
    LEGACY_VERIFY = "LEGACY_VERIFY"
    TRANSCRIPTION = "TRANSCRIPTION"
    VERIFICATION = "VERIFICATION"
    CONSENSUS_TRANSCRIPTION = "CONSENSUS_TRANSCRIPTION"
    AGENT_VERIFICATION = "AGENT_VERIFICATION"
    AGENT_BLOCK_VERIFICATION = "AGENT_BLOCK_VERIFICATION"


class AgentRuntimeEngine(StrEnum):
    OPENAI_AGENTS = "openai_agents"
    PI_AGENT = "pi_agent"


@dataclass(slots=True)
class VerificationTask:
    task_id: str
    trace_id: str
    document_id: str | None
    pipeline_profile: PipelineProfile | None
    filename: str
    content_type: str | None
    template_id: str | None
    debug: bool
    status: TaskStatus
    task_kind: TaskKind = TaskKind.LEGACY_VERIFY
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    report: VerificationReport | None = None
    transcription: TranscriptionResult | None = None
    verification: VerificationResult | None = None
    consensus_transcription: ConsensusTranscriptionResult | None = None
    error: VerificationError | None = None
    source_file_ref: ArtifactStoragePointer | None = None
    layout_evidence_ref: ArtifactStoragePointer | None = None
    artifacts: list[ArtifactReference] = field(default_factory=list)
    expected_fields_input: list[ExpectedFieldInput] = field(default_factory=list)
    expected_full_text: str | None = None
    # 任务提交时冻结，确保 Worker 重试不会切换 Agent Runtime。
    agent_runtime_engine: AgentRuntimeEngine | None = None


@dataclass(slots=True, frozen=True)
class PipelineBenchmarkPipelineResult:
    pipeline_profile: PipelineProfile
    verification_result: VerificationResult


@dataclass(slots=True, frozen=True)
class PipelineBenchmarkFieldResult:
    pipeline_profile: PipelineProfile
    field_result: FieldVerificationResult


@dataclass(slots=True, frozen=True)
class PipelineBenchmarkFieldComparison:
    field_key: str
    expected_text: str
    pipeline_items: list[PipelineBenchmarkFieldResult]


@dataclass(slots=True, frozen=True)
class VerificationBenchmarkResult:
    document_id: str
    template_id: str | None
    pipeline_results: list[PipelineBenchmarkPipelineResult]
    field_comparisons: list[PipelineBenchmarkFieldComparison]


@dataclass(slots=True)
class PreparedSourceDocument:
    filename: str
    content_type: str
    file_bytes: bytes
    preprocessed: bool = False
    preprocessor_name: str | None = None


class BlockSource(StrEnum):
    MINERU = "mineru"


class BlockCoordinateSpace(StrEnum):
    PIXEL = "pixel"
    NORMALIZED = "normalized"


class BlockPlanAction(StrEnum):
    USE_BLOCK_TEXT = "use_block_text"
    FALLBACK_OCR = "fallback_ocr"


@dataclass(slots=True)
class BlockConfidence:
    text: float | None = None
    layout: float | None = None


@dataclass(slots=True)
class BlockTextSpan:
    text: str
    bounding_box: BoundingBox | None = None


@dataclass(slots=True)
class BlockOcrHint:
    # 数据层块级 OCR 可消费的统一先验，不泄漏上游 parser 的原始协议字段。
    block_id: str
    block_type: str
    fallback_reason: str
    page_number: int
    reading_order: int
    bounding_box: BoundingBox
    mineru_text: str | None = None
    mineru_confidence: float | None = None
    spans: list[BlockTextSpan] = field(default_factory=list)


@dataclass(slots=True)
class BlockImageRef:
    page_number: int
    image_bytes: bytes
    mime_type: str
    width: int
    height: int


@dataclass(slots=True)
class DocumentBlock:
    block_id: str
    page_number: int
    bounding_box: BoundingBox
    block_type: str
    text: str
    reading_order: int
    source: BlockSource
    coordinate_space: BlockCoordinateSpace
    confidence: BlockConfidence | None = None
    spans: list[BlockTextSpan] = field(default_factory=list)


@dataclass(slots=True)
class ParsedPage:
    page_number: int
    width: int
    height: int
    image_ref: BlockImageRef


@dataclass(slots=True)
class ParsedDocument:
    filename: str
    content_type: str
    parser_name: str
    pages: list[ParsedPage]
    blocks: list[DocumentBlock]
    raw_summary: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class PlannedDocumentBlock:
    block: DocumentBlock
    action: BlockPlanAction
    reason: str


@dataclass(slots=True)
class CroppedBlockImage:
    block_id: str
    page_number: int
    image_bytes: bytes
    mime_type: str
    offset_x: float
    offset_y: float
    scale: float
    original_width: float
    original_height: float


@dataclass(slots=True)
class VisionModelRequest:
    system_prompt: str
    user_prompt: str
    image_bytes: bytes
    image_mime_type: str
    json_schema_name: str
    json_schema: dict[str, object]
    field_key: str | None = None
    stage_name: str | None = None


@dataclass(slots=True, frozen=True)
class TokenLogprobCandidate:
    token: str
    logprob: float | None


@dataclass(slots=True, frozen=True)
class TokenLogprob:
    token: str
    logprob: float | None
    top_candidates: list[TokenLogprobCandidate] = field(default_factory=list)


@dataclass(slots=True)
class VisionModelResponse:
    output_text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    token_logprobs: list[TokenLogprob] = field(default_factory=list)
    supports_logprobs: bool = False
    request_id: str | None = None


@dataclass(slots=True, frozen=True)
class StageMetricRecord:
    stage_name: str
    provider_name: str
    status: str
    duration_ms: float
    block_id: str | None = None
    round_index: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(slots=True)
class DocumentConsensusBlock:
    block_id: str
    block_type: str
    bounding_box: BoundingBox
    seed_text: str
    recognized_lines: list[RecognizedTextLine] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class ConsensusDecision:
    status: ConsensusStatus
    final_text: str
    reason: str
    disagreeing_providers: list[str]


@dataclass(slots=True, frozen=True)
class AgentFieldPlan:
    # 识别阶段只暴露字段标识，不暴露期望文本，避免泄漏核对答案。
    field_key: str


@dataclass(slots=True, frozen=True)
class RegionCandidate:
    candidate_id: str
    bounding_box: BoundingBox
    score: float
    rationale: str


@dataclass(slots=True, frozen=True)
class LosslessCropResult:
    candidate_id: str
    image_bytes: bytes
    image_mime_type: str
    width: int
    height: int
    bounding_box: BoundingBox


@dataclass(slots=True, frozen=True)
class RegionTranscriptionResult:
    candidate_id: str
    text: str
    confidence: float
    rationale: str


class GlyphWindowReliability(StrEnum):
    EXACT = "EXACT"
    HEURISTIC = "HEURISTIC"
    UNRESOLVED = "UNRESOLVED"


@dataclass(slots=True, frozen=True)
class OutlineUnitEvidence:
    outline_unit_id: str
    field_key: str | None
    fingerprint: str | None
    bounding_box: BoundingBox | None
    eligible: bool
    eligibility_reasons: tuple[str, ...]
    reading_order: int | None


@dataclass(slots=True, frozen=True)
class ParsedOutlineEvidence:
    schema_version: str | None
    regions_by_key: dict[str, BoundingBox]
    units_by_key: dict[str, tuple[OutlineUnitEvidence, ...]]
    visual_profile_version: str | None = None
    fingerprint_algorithm: str | None = None
    reference_image_verified: bool = False
    integrity_verified: bool = False
    truncated: bool = False
    error: str | None = None


@dataclass(slots=True, frozen=True)
class GlyphWindow:
    char_index: int
    character: str
    image_bytes: bytes
    image_mime_type: str
    left_px: int
    top_px: int
    width_px: int
    height_px: int
    segmentation_mode: str
    reliability: GlyphWindowReliability = GlyphWindowReliability.HEURISTIC


@dataclass(slots=True, frozen=True)
class GlyphRefineResult:
    resolved_char: str | None
    confidence: float
    rationale: str
    candidate_chars: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class ProviderRegionOcrResult:
    provider_name: str
    text: str
    confidence: float
    rationale: str
    normalized_text: str
    error_message: str | None = None
    raw_text: str | None = None
    audit_flags: list[dict[str, object]] = field(default_factory=list)
    pixel_refine_events: list[dict[str, object]] = field(default_factory=list)
    unresolved_ambiguities: list[str] = field(default_factory=list)
    provider_tier: str = "unknown"
    circuit_state: str = "unavailable"
    provider_inflight: int = 0
    provider_wait_timeout_count: int = 0
    provider_wait_ms: float = 0.0
    provider_request_id: str | None = None
    provider_output_preview: str | None = None
    provider_output_sha256: str | None = None


@dataclass(slots=True, frozen=True)
class CandidateOcrMatrix:
    candidate: RegionCandidate
    crop: LosslessCropResult | None
    provider_results: list[ProviderRegionOcrResult]
    crop_error: str | None = None


@dataclass(slots=True, frozen=True)
class PlannedFieldCapture:
    candidate: RegionCandidate
    crop: LosslessCropResult | None
    crop_error: str | None = None


@dataclass(slots=True, frozen=True)
class PreparedFieldCapture:
    field_plan: AgentFieldPlan
    candidate_attempts: list[list[RegionCandidate]]
    planned_captures: list[PlannedFieldCapture]


@dataclass(slots=True, frozen=True)
class DocumentCapturePlanField:
    field_key: str
    candidates: list[RegionCandidate]


@dataclass(slots=True, frozen=True)
class DocumentCapturePlan:
    fields: list[DocumentCapturePlanField]


@dataclass(slots=True, frozen=True)
class DocumentFieldCaptureBundle:
    plan: DocumentCapturePlan
    prepared_fields: list[PreparedFieldCapture]
    stage_metrics: list[StageMetricRecord] = field(default_factory=list)
    capture_sheet_png: bytes | None = None


@dataclass(slots=True, frozen=True)
class RefereeDecision:
    final_text: str
    confidence: float
    rationale: str
    selected_candidate_id: str | None
    selected_provider_name: str | None
    disagreeing_providers: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class FieldDecisionOutcome:
    field_key: str
    recognized_text: str
    confidence: float
    decision_reason: str
    selected_candidate_id: str | None
    selected_provider_name: str | None
    bounding_box: BoundingBox | None
    disagreeing_providers: list[str] = field(default_factory=list)
    provider_results: list[ProviderRegionOcrResult] = field(default_factory=list)
    raw_recognized_text: str | None = None
    audit_applied: bool = False


@dataclass(slots=True, frozen=True)
class PromptManifestEntry:
    name: str
    path: str
    version: str
    sha256: str


def build_prompt_manifest_digest(manifest: list["PromptManifestEntry"]) -> str:
    digest_input = "\n".join(f"{item.name}:{item.sha256}" for item in manifest)
    return sha256(digest_input.encode("utf-8")).hexdigest()


@dataclass(slots=True, frozen=True)
class FieldAgentExecution:
    field_plan: AgentFieldPlan
    candidate_attempts: list[list[RegionCandidate]]
    candidate_matrices: list[CandidateOcrMatrix]
    decision: FieldDecisionOutcome
    manager_notes: str | None = None
    stage_metrics: list[StageMetricRecord] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class PlannedChunk:
    chunk_id: str
    chunk_type: str
    bounding_box: BoundingBox
    reading_order: int
    duplicate_group: str | None = None
    ignore: bool = False
    rationale: str = ""


@dataclass(slots=True, frozen=True)
class BlockPlan:
    chunks: list[PlannedChunk]


@dataclass(slots=True, frozen=True)
class SplitChunkArtifact:
    chunk_id: str
    chunk_type: str
    image_bytes: bytes | None
    image_mime_type: str
    width: int
    height: int
    bounding_box: BoundingBox
    reading_order: int
    duplicate_group: str | None = None
    ignore: bool = False
    rationale: str = ""
    artifact_id: str | None = None
    storage_pointer: ArtifactStoragePointer | None = None


@dataclass(slots=True, frozen=True)
class ChunkOcrMatrix:
    chunk: SplitChunkArtifact
    provider_results: list[ProviderRegionOcrResult]


@dataclass(slots=True, frozen=True)
class ChunkRefereeDecision:
    final_text: str
    confidence: float
    rationale: str
    selected_provider_name: str | None
    disagreeing_providers: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class ChunkDecisionOutcome:
    chunk_id: str
    chunk_type: str
    recognized_text: str
    confidence: float
    decision_reason: str
    selected_provider_name: str | None
    bounding_box: BoundingBox
    reading_order: int
    ignore: bool = False
    disagreeing_providers: list[str] = field(default_factory=list)
    provider_results: list[ProviderRegionOcrResult] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class BlockAgentExecution:
    block_plan: BlockPlan
    split_chunks: list[SplitChunkArtifact]
    chunk_matrices: list[ChunkOcrMatrix]
    decisions: list[ChunkDecisionOutcome]
    manager_notes: str | None = None
    stage_metrics: list[StageMetricRecord] = field(default_factory=list)
    runtime_artifacts: list["AgentRuntimeArtifact"] = field(default_factory=list)
    force_review_reason: str | None = None


@dataclass(slots=True, frozen=True)
class AgentRuntimeArtifact:
    name: str
    content: str
    summary: dict[str, object] = field(default_factory=dict)
