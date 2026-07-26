from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class PipelineProfile(StrEnum):
    OCR_ONLY = "ocr_only"
    VLM_ONLY = "vlm_only"
    OCR_THEN_LLM = "ocr_then_llm"
    AGENT_VLM_ONLY = "agent_vlm_only"
    AGENT_BLOCK_VLM = "agent_block_vlm"


class VerificationStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"


class VisualEvidenceLevel(StrEnum):
    PIXELS_ONLY = "PIXELS_ONLY"
    STRUCTURE_ASSISTED = "STRUCTURE_ASSISTED"
    PROFILE_ASSISTED = "PROFILE_ASSISTED"


class VisualEvidenceStatus(StrEnum):
    MATCH_EVIDENCE = "MATCH_EVIDENCE"
    MISMATCH_EVIDENCE = "MISMATCH_EVIDENCE"
    UNRESOLVED = "UNRESOLVED"


class ConsensusStatus(StrEnum):
    AGREED = "AGREED"
    REVIEW = "REVIEW"


class ComparisonRule(StrEnum):
    EXACT_MATCH = "exact_match"
    VERBATIM_MATCH = "verbatim_match"


@dataclass(slots=True)
class ExpectedField:
    field_key: str
    expected_text: str
    comparison_rule: ComparisonRule
    review_confidence_threshold: float


@dataclass(slots=True)
class BoundingBox:
    left: float
    top: float
    width: float
    height: float


@dataclass(slots=True)
class RecognizedTextLine:
    text: str
    confidence: float
    provider_name: str
    bounding_box: BoundingBox
    polygon: tuple[tuple[float, float], ...]


@dataclass(slots=True)
class OcrProviderResult:
    lines: list[RecognizedTextLine]
    artifact_json: str
    summary: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class TextPostProcessResult:
    text: str
    confidence: float
    provider_name: str


@dataclass(slots=True)
class ArtifactReference:
    artifact_id: str
    stage_name: str
    provider_name: str
    content_type: str
    storage_uri: str
    summary: dict[str, object] = field(default_factory=dict)
    sha256: str | None = None
    etag: str | None = None
    content_length: int | None = None


@dataclass(slots=True)
class ArtifactStoragePointer:
    storage_key: str
    storage_uri: str
    content_length: int
    sha256: str | None = None
    etag: str | None = None


@dataclass(slots=True)
class VerificationError:
    code: str
    message: str
    retryable: bool


@dataclass(slots=True)
class CanonicalExtractionItem:
    field_key: str
    text: str
    confidence: float
    provider_name: str
    pipeline_profile: PipelineProfile
    evidence_bbox: BoundingBox | None = None
    source_stage: str = "unknown"
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None


@dataclass(slots=True)
class VerificationEvidence:
    provider_name: str
    confidence: float
    pipeline_profile: PipelineProfile
    source_stage: str
    bounding_box: BoundingBox | None = None


@dataclass(slots=True)
class VerificationMismatchLocation:
    bounding_box: BoundingBox | None = None
    diff_spans: list[dict[str, object]] = field(default_factory=list)


@dataclass(slots=True)
class VerificationItem:
    field_key: str
    expected_text: str
    actual_text: str
    status: VerificationStatus
    matched_rule: str
    decision_reason: str
    recognized_text: str = ""
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None
    diffs: list[dict[str, object]] = field(default_factory=list)
    mismatch_location: VerificationMismatchLocation | None = None
    evidence: VerificationEvidence | None = None


@dataclass(slots=True)
class VerificationSummary:
    checked_field_count: int
    pass_count: int
    fail_count: int
    review_count: int


@dataclass(slots=True)
class VerificationReport:
    status: VerificationStatus
    summary: VerificationSummary
    items: list[VerificationItem]
    pipeline_profile: PipelineProfile
    artifacts: list[ArtifactReference] = field(default_factory=list)


class WorkflowStage(StrEnum):
    NORMALIZE = "normalize"
    PARSE_STRUCTURED = "parse_structured"
    TRANSCRIBE_PAGE_OR_BLOCK = "transcribe_page_or_block"
    REWRITE_OR_RECOVER = "rewrite_or_recover"
    FUSE_TRANSCRIPT = "fuse_transcript"
    COMPARE_FIELDS = "compare_fields"
    BUILD_VIEW = "build_view"


@dataclass(slots=True)
class NormalizedDocument:
    filename: str
    content_type: str
    source_filename: str
    source_content_type: str


@dataclass(slots=True)
class TranscriptLine:
    text: str
    confidence: float
    provider_name: str
    bounding_box: BoundingBox
    source_stage: str
    polygon: tuple[tuple[float, float], ...] = field(default_factory=tuple)


@dataclass(slots=True)
class TranscriptBlock:
    block_id: str
    page_number: int
    text: str
    provider_name: str
    confidence: float
    bounding_box: BoundingBox
    source_stage: str
    block_type: str = "text"
    lines: list[TranscriptLine] = field(default_factory=list)


@dataclass(slots=True)
class TranscriptionResult:
    normalized_document: NormalizedDocument
    blocks: list[TranscriptBlock]
    full_text: str
    executed_stages: list[WorkflowStage] = field(default_factory=list)


@dataclass(slots=True)
class ExpectedFieldInput:
    field_key: str
    expected_text: str
    comparison_rule: ComparisonRule = ComparisonRule.EXACT_MATCH
    required: bool = True
    review_confidence_threshold: float = 0.6


@dataclass(slots=True)
class VerificationReviewItem:
    block_id: str
    reason: str
    recognized_text: str
    bounding_box: BoundingBox | None = None
    confidence: float | None = None


@dataclass(slots=True)
class VerificationOverlaySummary:
    text_block_count: int
    suspicious_block_count: int
    suspicious_char_count: int
    low_confidence_block_count: int


@dataclass(slots=True)
class VisualCharacterEvidence:
    expected_char: str
    observed_char: str | None
    char_index: int
    bounding_box: BoundingBox | None
    candidates: list[str] = field(default_factory=list)
    outline_unit_id: str | None = None
    fingerprint: str | None = None
    status: VisualEvidenceStatus = VisualEvidenceStatus.UNRESOLVED
    decision_reason: str = "glyph_evidence_unavailable"


@dataclass(slots=True)
class VisualFieldEvidence:
    field_key: str
    status: VisualEvidenceStatus
    evidence_level: VisualEvidenceLevel
    decision_reason: str
    bounding_box: BoundingBox | None
    characters: list[VisualCharacterEvidence] = field(default_factory=list)


@dataclass(slots=True)
class VisualVerificationResult:
    evidence_level: VisualEvidenceLevel
    fields: list[VisualFieldEvidence] = field(default_factory=list)
    layout_evidence_error: str | None = None
    evidence_source: str = "outline-sidecar"
    verifier_version: str = "outline-verifier/v2"
    visual_profile_version: str | None = None
    reference_image_verified: bool = False
    dictionary_version: str | None = None
    dictionary_digest: str | None = None
    unknown_glyph_count: int = 0
    ambiguous_glyph_count: int = 0
    unknown_glyphs: list[dict[str, object]] = field(default_factory=list)


@dataclass(slots=True)
class FullDocumentVerification:
    expected_text: str
    actual_text: str
    status: VerificationStatus
    matched_rule: str
    decision_reason: str
    review_items: list[VerificationReviewItem] = field(default_factory=list)
    mismatch_location: VerificationMismatchLocation | None = None
    auto_pass_eligible: bool = False
    overlay_summary: VerificationOverlaySummary | None = None


@dataclass(slots=True)
class FieldVerificationResult:
    field_key: str
    expected_text: str
    actual_text: str
    status: VerificationStatus
    matched_rule: str
    decision_reason: str
    recognized_text: str = ""
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None
    diffs: list[dict[str, object]] = field(default_factory=list)
    mismatch_location: VerificationMismatchLocation | None = None
    evidence: VerificationEvidence | None = None


@dataclass(slots=True)
class VerificationResult:
    status: VerificationStatus
    summary: VerificationSummary
    items: list[FieldVerificationResult]
    artifacts: list[ArtifactReference] = field(default_factory=list)
    full_document: FullDocumentVerification | None = None
    visual_evidence: VisualVerificationResult | None = None


@dataclass(slots=True)
class ConsensusCandidate:
    provider_name: str
    round_index: int
    text: str
    confidence: float
    normalized_text: str
    bounding_box: BoundingBox


@dataclass(slots=True)
class ConsensusBlock:
    block_id: str
    block_type: str
    bounding_box: BoundingBox
    final_text: str
    consensus_status: ConsensusStatus
    candidates: list[ConsensusCandidate] = field(default_factory=list)
    recheck_count: int = 0


@dataclass(slots=True)
class ConsensusReviewItem:
    block_id: str
    reason: str
    focus_bounding_box: BoundingBox
    provider_disagreements: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ConsensusTranscriptionSummary:
    total_block_count: int
    agreed_block_count: int
    review_block_count: int
    provider_names: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ConsensusTranscriptionResult:
    summary: ConsensusTranscriptionSummary
    full_text: str
    blocks: list[ConsensusBlock] = field(default_factory=list)
    review_items: list[ConsensusReviewItem] = field(default_factory=list)
    artifacts: list[ArtifactReference] = field(default_factory=list)
