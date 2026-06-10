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


@dataclass(slots=True)
class ExpectedField:
    field_key: str
    expected_text: str


@dataclass(slots=True)
class CanonicalExtractionItem:
    field_key: str
    text: str
    confidence: float
    provider_name: str
    pipeline_profile: PipelineProfile
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None


@dataclass(slots=True)
class VerificationEvidence:
    provider_name: str
    confidence: float
    pipeline_profile: PipelineProfile


@dataclass(slots=True)
class VerificationItem:
    field_key: str
    expected_text: str
    actual_text: str
    status: VerificationStatus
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
