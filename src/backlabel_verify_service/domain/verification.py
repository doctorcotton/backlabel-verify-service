from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from backlabel_verify_service.domain.models import (
    BoundingBox,
    CanonicalExtractionItem,
    ComparisonRule,
    ExpectedField,
    RecognizedTextLine,
    VerificationEvidence,
    VerificationItem,
    VerificationReport,
    VerificationStatus,
    VerificationSummary,
)


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\s*([,:;])\s*", r"\1", normalized)
    return normalized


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


def project_text_lines_to_extractions(
    *,
    expected_fields: list[ExpectedField],
    recognized_lines: list[RecognizedTextLine],
    pipeline_profile: object,
    source_stage: str,
) -> list[CanonicalExtractionItem]:
    ordered_lines = sorted(
        recognized_lines,
        key=lambda line: (line.bounding_box.top, line.bounding_box.left),
    )
    extraction_items: list[CanonicalExtractionItem] = []

    for expected_field in expected_fields:
        best_line = _select_best_matching_line(
            expected_text=expected_field.expected_text,
            recognized_lines=ordered_lines,
        )
        if best_line is None:
            continue
        extraction_items.append(
            CanonicalExtractionItem(
                field_key=expected_field.field_key,
                text=best_line.text,
                confidence=best_line.confidence,
                provider_name=best_line.provider_name,
                pipeline_profile=pipeline_profile,
                evidence_bbox=BoundingBox(
                    left=best_line.bounding_box.left,
                    top=best_line.bounding_box.top,
                    width=best_line.bounding_box.width,
                    height=best_line.bounding_box.height,
                ),
                source_stage=source_stage,
                ocr_raw_text=best_line.text,
            )
        )
    return extraction_items


def compare_extractions(
    expected_fields: list[ExpectedField],
    extraction_items: list[CanonicalExtractionItem],
    pipeline_profile: object | None = None,
) -> VerificationReport:
    extraction_map = {item.field_key: item for item in extraction_items}
    items: list[VerificationItem] = []

    for expected_field in expected_fields:
        extraction_item = extraction_map.get(expected_field.field_key)
        if extraction_item is None:
            items.append(
                VerificationItem(
                    field_key=expected_field.field_key,
                    expected_text=expected_field.expected_text,
                    actual_text="",
                    status=VerificationStatus.FAIL,
                    matched_rule="missing_as_fail",
                    decision_reason="expected_field_missing",
                )
            )
            continue

        actual_text = extraction_item.text
        normalized_expected_text = normalize_text(expected_field.expected_text)
        normalized_actual_text = normalize_text(actual_text)
        diffs = build_character_diffs(expected_field.expected_text, actual_text)
        evidence = VerificationEvidence(
            provider_name=extraction_item.provider_name,
            confidence=extraction_item.confidence,
            pipeline_profile=extraction_item.pipeline_profile,
            source_stage=extraction_item.source_stage,
            bounding_box=extraction_item.evidence_bbox,
        )
        status, decision_reason = _resolve_status(
            expected_field=expected_field,
            extraction_item=extraction_item,
            normalized_expected_text=normalized_expected_text,
            normalized_actual_text=normalized_actual_text,
        )
        items.append(
            VerificationItem(
                field_key=expected_field.field_key,
                expected_text=expected_field.expected_text,
                actual_text=actual_text,
                status=status,
                matched_rule=expected_field.comparison_rule.value,
                decision_reason=decision_reason,
                ocr_raw_text=extraction_item.ocr_raw_text,
                llm_corrected_text=extraction_item.llm_corrected_text,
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

    resolved_profile = extraction_items[0].pipeline_profile if extraction_items else pipeline_profile
    return VerificationReport(
        status=overall_status,
        summary=VerificationSummary(
            checked_field_count=len(expected_fields),
            pass_count=pass_count,
            fail_count=fail_count,
            review_count=review_count,
        ),
        items=items,
        pipeline_profile=resolved_profile,
    )


def _resolve_status(
    *,
    expected_field: ExpectedField,
    extraction_item: CanonicalExtractionItem,
    normalized_expected_text: str,
    normalized_actual_text: str,
) -> tuple[VerificationStatus, str]:
    if expected_field.comparison_rule != ComparisonRule.EXACT_MATCH:
        raise ValueError(f"unsupported comparison rule: {expected_field.comparison_rule}")

    if extraction_item.text == expected_field.expected_text:
        return VerificationStatus.PASS, "exact_text_matched"
    if normalized_expected_text == normalized_actual_text:
        return VerificationStatus.PASS, "normalized_text_matched"
    if extraction_item.confidence < expected_field.review_confidence_threshold:
        return VerificationStatus.REVIEW, "text_mismatch_but_low_confidence"
    return VerificationStatus.FAIL, "text_mismatch_with_high_confidence"


def _select_best_matching_line(
    *,
    expected_text: str,
    recognized_lines: list[RecognizedTextLine],
) -> RecognizedTextLine | None:
    normalized_expected_text = normalize_text(expected_text)
    ranked_lines = [
        (
            SequenceMatcher(a=normalized_expected_text, b=normalize_text(line.text)).ratio(),
            line.confidence,
            line,
        )
        for line in recognized_lines
        if line.text.strip()
    ]
    if not ranked_lines:
        return None
    return max(ranked_lines, key=lambda item: (item[0], item[1]))[2]
