from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class PipelineProfile(StrEnum):
    OCR_ONLY = "ocr_only"
    VLM_ONLY = "vlm_only"
    OCR_THEN_LLM = "ocr_then_llm"


class VerificationStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW = "REVIEW"


class ComparisonRule(StrEnum):
    EXACT_MATCH = "exact_match"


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


@dataclass(slots=True)
class ArtifactStoragePointer:
    storage_key: str
    storage_uri: str
    content_length: int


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
class VerificationItem:
    field_key: str
    expected_text: str
    actual_text: str
    status: VerificationStatus
    matched_rule: str
    decision_reason: str
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None
    diffs: list[dict[str, str]] = field(default_factory=list)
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
class FieldVerificationResult:
    field_key: str
    expected_text: str
    actual_text: str
    status: VerificationStatus
    matched_rule: str
    decision_reason: str
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None
    diffs: list[dict[str, str]] = field(default_factory=list)
    evidence: VerificationEvidence | None = None


@dataclass(slots=True)
class VerificationResult:
    status: VerificationStatus
    summary: VerificationSummary
    items: list[FieldVerificationResult]
    artifacts: list[ArtifactReference] = field(default_factory=list)
