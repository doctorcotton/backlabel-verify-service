from __future__ import annotations

from difflib import SequenceMatcher

from backlabel_verify_service.domain.models import (
    CanonicalExtractionItem,
    ExpectedField,
    VerificationEvidence,
    VerificationItem,
    VerificationReport,
    VerificationStatus,
    VerificationSummary,
)

REVIEW_CONFIDENCE_THRESHOLD = 0.6


def build_character_diffs(expected_text: str, actual_text: str) -> list[dict[str, str]]:
    diffs: list[dict[str, str]] = []
    matcher = SequenceMatcher(a=list(expected_text), b=list(actual_text))
    for opcode, left_start, left_end, right_start, right_end in matcher.get_opcodes():
        if opcode == "equal":
            continue
        diffs.append(
            {
                "type": opcode,
                "expected": "".join(expected_text[left_start:left_end]),
                "actual": "".join(actual_text[right_start:right_end]),
            }
        )
    return diffs


def resolve_item_status(extraction_item: CanonicalExtractionItem, diffs: list[dict[str, str]]) -> VerificationStatus:
    if not diffs:
        return VerificationStatus.PASS
    if extraction_item.confidence < REVIEW_CONFIDENCE_THRESHOLD:
        return VerificationStatus.REVIEW
    return VerificationStatus.FAIL


def compare_extractions(
    expected_fields: list[ExpectedField],
    extraction_items: list[CanonicalExtractionItem],
    pipeline_profile: str | None = None,
) -> VerificationReport:
    extraction_map = {item.field_key: item for item in extraction_items}
    items: list[VerificationItem] = []

    for expected_field in expected_fields:
        extraction_item = extraction_map.get(expected_field.field_key)
        actual_text = extraction_item.text if extraction_item else ""
        diffs = build_character_diffs(expected_field.expected_text, actual_text)
        status = (
            resolve_item_status(extraction_item, diffs)
            if extraction_item is not None
            else VerificationStatus.FAIL
        )
        evidence = (
            VerificationEvidence(
                provider_name=extraction_item.provider_name,
                confidence=extraction_item.confidence,
                pipeline_profile=extraction_item.pipeline_profile,
                source_stage=extraction_item.source_stage,
                bounding_box=extraction_item.evidence_bbox,
            )
            if extraction_item is not None
            else None
        )
        items.append(
            VerificationItem(
                field_key=expected_field.field_key,
                expected_text=expected_field.expected_text,
                actual_text=actual_text,
                status=status,
                ocr_raw_text=extraction_item.ocr_raw_text if extraction_item is not None else None,
                llm_corrected_text=extraction_item.llm_corrected_text if extraction_item is not None else None,
                diffs=diffs,
                evidence=evidence,
            )
        )

    pass_count = sum(1 for item in items if item.status == VerificationStatus.PASS)
    fail_count = sum(1 for item in items if item.status == VerificationStatus.FAIL)
    review_count = sum(1 for item in items if item.status == VerificationStatus.REVIEW)
    overall_status = VerificationStatus.PASS
    if fail_count > 0:
        overall_status = VerificationStatus.FAIL
    elif review_count > 0:
        overall_status = VerificationStatus.REVIEW

    return VerificationReport(
        status=overall_status,
        summary=VerificationSummary(
            checked_field_count=len(expected_fields),
            pass_count=pass_count,
            fail_count=fail_count,
            review_count=review_count,
        ),
        items=items,
        pipeline_profile=extraction_items[0].pipeline_profile if extraction_items else pipeline_profile,
    )
