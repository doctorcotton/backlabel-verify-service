from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from statistics import mean

from backlabel_verify_service.domain.field_column_projection import (
    filter_lines_for_nutrition_field,
    infer_nutrition_column_role,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    CanonicalExtractionItem,
    ComparisonRule,
    ExpectedField,
    RecognizedTextLine,
    VerificationEvidence,
    VerificationItem,
    VerificationMismatchLocation,
    VerificationReport,
    VerificationStatus,
    VerificationSummary,
    VisualEvidenceStatus,
    VisualVerificationResult,
    FieldVerificationResult,
    VerificationResult,
)


@dataclass(slots=True)
class _TextCandidate:
    text: str
    confidence: float
    provider_name: str
    bounding_box: BoundingBox


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\s*([,:;])\s*", r"\1", normalized)
    return normalized


def build_character_diffs(expected_text: str, actual_text: str) -> list[dict[str, object]]:
    diffs: list[dict[str, object]] = []
    matcher = SequenceMatcher(a=list(expected_text), b=list(actual_text))
    for opcode, left_start, left_end, right_start, right_end in matcher.get_opcodes():
        if opcode == "equal":
            continue
        diffs.append(
            {
                "type": opcode,
                "expectedText": "".join(expected_text[left_start:left_end]),
                "actualText": "".join(actual_text[right_start:right_end]),
                "expectedStart": left_start,
                "expectedEnd": left_end,
                "actualStart": right_start,
                "actualEnd": right_end,
            }
        )
    return diffs


def apply_deterministic_visual_gate(
    verification_result: VerificationResult,
    *,
    visual_evidence: VisualVerificationResult,
    has_unresolved_ambiguity: bool = False,
) -> VerificationResult:
    """统一执行最终门禁；语义模型本身永远不能证明视觉一致。"""

    evidence_by_key = {field.field_key: field for field in visual_evidence.fields}
    gated_items: list[FieldVerificationResult] = []
    for item in verification_result.items:
        evidence = evidence_by_key.get(item.field_key)
        semantic_exact = item.actual_text == item.expected_text
        if evidence is not None and evidence.status == VisualEvidenceStatus.MISMATCH_EVIDENCE:
            item.status = VerificationStatus.FAIL
            item.decision_reason = "deterministic_outline_mismatch"
        elif (
            semantic_exact
            and evidence is not None
            and evidence.status == VisualEvidenceStatus.MATCH_EVIDENCE
            and not has_unresolved_ambiguity
        ):
            item.status = VerificationStatus.PASS
            item.decision_reason = "semantic_exact_and_outline_match"
        else:
            item.status = VerificationStatus.REVIEW
            if has_unresolved_ambiguity:
                item.decision_reason = "provider_ambiguity_unresolved"
            elif not semantic_exact:
                item.decision_reason = "semantic_text_not_exact"
            elif evidence is None:
                item.decision_reason = "independent_visual_evidence_missing"
            else:
                item.decision_reason = evidence.decision_reason
        gated_items.append(item)

    if verification_result.full_document is not None:
        verification_result.full_document.status = VerificationStatus.REVIEW
        verification_result.full_document.auto_pass_eligible = False
        verification_result.full_document.decision_reason = "full_document_reading_order_unverified"

    pass_count = sum(item.status == VerificationStatus.PASS for item in gated_items)
    fail_count = sum(item.status == VerificationStatus.FAIL for item in gated_items)
    review_count = sum(item.status == VerificationStatus.REVIEW for item in gated_items)
    verification_result.summary = VerificationSummary(
        checked_field_count=len(gated_items),
        pass_count=pass_count,
        fail_count=fail_count,
        review_count=review_count,
    )
    if fail_count:
        verification_result.status = VerificationStatus.FAIL
    elif review_count or verification_result.full_document is not None or not gated_items:
        verification_result.status = VerificationStatus.REVIEW
    else:
        verification_result.status = VerificationStatus.PASS
    verification_result.visual_evidence = visual_evidence
    return verification_result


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
    candidates = _build_text_candidates(ordered_lines)
    extraction_items: list[CanonicalExtractionItem] = []

    for expected_field in expected_fields:
        field_candidates = candidates
        if infer_nutrition_column_role(expected_field.field_key) is not None:
            scoped_lines = filter_lines_for_nutrition_field(
                field_key=expected_field.field_key,
                recognized_lines=ordered_lines,
            )
            if scoped_lines:
                scoped_candidates = _build_text_candidates(scoped_lines)
                field_candidates = _prefer_better_candidates(
                    expected_text=expected_field.expected_text,
                    primary_candidates=scoped_candidates,
                    fallback_candidates=candidates,
                )
        best_candidate = _select_best_matching_candidate(
            expected_text=expected_field.expected_text,
            candidates=field_candidates,
        )
        if best_candidate is None:
            continue
        extraction_items.append(
            CanonicalExtractionItem(
                field_key=expected_field.field_key,
                text=best_candidate.text,
                confidence=best_candidate.confidence,
                provider_name=best_candidate.provider_name,
                pipeline_profile=pipeline_profile,
                evidence_bbox=BoundingBox(
                    left=best_candidate.bounding_box.left,
                    top=best_candidate.bounding_box.top,
                    width=best_candidate.bounding_box.width,
                    height=best_candidate.bounding_box.height,
                ),
                source_stage=source_stage,
                ocr_raw_text=best_candidate.text,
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
                    recognized_text="",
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
                recognized_text=actual_text,
                ocr_raw_text=extraction_item.ocr_raw_text,
                llm_corrected_text=extraction_item.llm_corrected_text,
                diffs=diffs,
                mismatch_location=(
                    VerificationMismatchLocation(
                        bounding_box=extraction_item.evidence_bbox,
                        diff_spans=diffs,
                    )
                    if diffs
                    else None
                ),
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
    if expected_field.comparison_rule not in {ComparisonRule.EXACT_MATCH, ComparisonRule.VERBATIM_MATCH}:
        raise ValueError(f"unsupported comparison rule: {expected_field.comparison_rule}")

    if extraction_item.text == expected_field.expected_text:
        return VerificationStatus.PASS, "exact_text_matched"
    if (
        expected_field.comparison_rule == ComparisonRule.EXACT_MATCH
        and normalized_expected_text == normalized_actual_text
    ):
        return VerificationStatus.PASS, "normalized_text_matched"
    if extraction_item.confidence < expected_field.review_confidence_threshold:
        return VerificationStatus.REVIEW, "text_mismatch_but_low_confidence"
    return VerificationStatus.FAIL, "text_mismatch_with_high_confidence"


def _prefer_better_candidates(
    *,
    expected_text: str,
    primary_candidates: list[_TextCandidate],
    fallback_candidates: list[_TextCandidate],
) -> list[_TextCandidate]:
    primary_best = _select_best_matching_candidate(
        expected_text=expected_text,
        candidates=primary_candidates,
    )
    fallback_best = _select_best_matching_candidate(
        expected_text=expected_text,
        candidates=fallback_candidates,
    )
    if primary_best is None:
        return fallback_candidates
    if fallback_best is None:
        return primary_candidates

    primary_score = SequenceMatcher(
        a=normalize_text(expected_text),
        b=normalize_text(primary_best.text),
    ).ratio()
    fallback_score = SequenceMatcher(
        a=normalize_text(expected_text),
        b=normalize_text(fallback_best.text),
    ).ratio()
    if primary_score + 0.03 >= fallback_score:
        return primary_candidates
    return fallback_candidates


def _select_best_matching_candidate(
    *,
    expected_text: str,
    candidates: list[_TextCandidate],
) -> _TextCandidate | None:
    if _looks_like_barcode_field(expected_text):
        ranked_barcode_candidates = [
            (
                SequenceMatcher(a=_digits_only(expected_text), b=_digits_only(candidate.text)).ratio(),
                candidate.confidence,
                candidate,
            )
            for candidate in candidates
            if _looks_like_barcode_candidate(candidate.text)
        ]
        if not ranked_barcode_candidates:
            return None
        return max(ranked_barcode_candidates, key=lambda item: (item[0], item[1]))[2]

    normalized_expected_text = normalize_text(expected_text)
    ranked_candidates = [
        (
            SequenceMatcher(a=normalized_expected_text, b=normalize_text(candidate.text)).ratio(),
            candidate.confidence,
            candidate,
        )
        for candidate in candidates
        if candidate.text.strip()
    ]
    if not ranked_candidates:
        return None
    return max(ranked_candidates, key=lambda item: (item[0], item[1]))[2]


def _looks_like_barcode_field(expected_text: str) -> bool:
    digits = _digits_only(expected_text)
    compact = re.sub(r"\s+", "", normalize_text(expected_text))
    return len(digits) >= 8 and digits == compact


def _looks_like_barcode_candidate(candidate_text: str) -> bool:
    compact = re.sub(r"[\s-]+", "", normalize_text(candidate_text))
    return len(compact) >= 8 and compact.isdigit()


def _digits_only(value: str) -> str:
    return "".join(char for char in value if char.isdigit())


def _build_text_candidates(recognized_lines: list[RecognizedTextLine]) -> list[_TextCandidate]:
    # 单行 OCR 对长文案和多行字段不稳定，这里额外合成连续文本块候选。
    candidates: dict[str, _TextCandidate] = {}
    for line in recognized_lines:
        _store_candidate(
            candidates,
            _TextCandidate(
                text=line.text,
                confidence=line.confidence,
                provider_name=line.provider_name,
                bounding_box=line.bounding_box,
            ),
        )

    max_window_size = min(24, len(recognized_lines))
    _extend_with_consecutive_windows(
        candidates=candidates,
        ordered_lines=recognized_lines,
        max_window_size=max_window_size,
    )
    for clustered_lines in _cluster_lines_by_x_axis(recognized_lines):
        _extend_with_consecutive_windows(
            candidates=candidates,
            ordered_lines=clustered_lines,
            max_window_size=min(max_window_size, len(clustered_lines)),
        )
    return list(candidates.values())


def _extend_with_consecutive_windows(
    *,
    candidates: dict[str, _TextCandidate],
    ordered_lines: list[RecognizedTextLine],
    max_window_size: int,
) -> None:
    for start_index in range(len(ordered_lines)):
        current_block: list[RecognizedTextLine] = []
        previous_line: RecognizedTextLine | None = None
        for current_line in ordered_lines[start_index : start_index + max_window_size]:
            if previous_line is not None:
                gap = current_line.bounding_box.top - (
                    previous_line.bounding_box.top + previous_line.bounding_box.height
                )
                if gap > max(previous_line.bounding_box.height, current_line.bounding_box.height) * 2.2:
                    break
            current_block.append(current_line)
            previous_line = current_line
            if len(current_block) < 2:
                continue
            _store_candidate(
                candidates,
                _TextCandidate(
                    text="\n".join(line.text for line in current_block),
                    confidence=mean(line.confidence for line in current_block),
                    provider_name=current_block[0].provider_name,
                    bounding_box=_merge_bounding_boxes(
                        [line.bounding_box for line in current_block]
                    ),
                ),
            )


def _cluster_lines_by_x_axis(
    recognized_lines: list[RecognizedTextLine],
) -> list[list[RecognizedTextLine]]:
    clusters: list[dict[str, object]] = []
    for line in sorted(
        recognized_lines,
        key=lambda item: (
            item.bounding_box.left + item.bounding_box.width / 2,
            item.bounding_box.top,
        ),
    ):
        center_x = line.bounding_box.left + line.bounding_box.width / 2
        attached_cluster: dict[str, object] | None = None
        for cluster in clusters:
            if abs(center_x - float(cluster["center_x"])) <= 120:
                attached_cluster = cluster
                break
        if attached_cluster is None:
            attached_cluster = {"center_x": center_x, "lines": []}
            clusters.append(attached_cluster)
        attached_cluster["lines"].append(line)
        attached_cluster["center_x"] = mean(
            item.bounding_box.left + item.bounding_box.width / 2
            for item in attached_cluster["lines"]
        )
    return [
        sorted(cluster["lines"], key=lambda item: item.bounding_box.top)
        for cluster in clusters
    ]


def _merge_bounding_boxes(boxes: list[BoundingBox]) -> BoundingBox:
    left = min(box.left for box in boxes)
    top = min(box.top for box in boxes)
    right = max(box.left + box.width for box in boxes)
    bottom = max(box.top + box.height for box in boxes)
    return BoundingBox(
        left=left,
        top=top,
        width=right - left,
        height=bottom - top,
    )


def _store_candidate(
    candidates: dict[str, _TextCandidate],
    candidate: _TextCandidate,
) -> None:
    existing_candidate = candidates.get(candidate.text)
    if existing_candidate is None or candidate.confidence > existing_candidate.confidence:
        candidates[candidate.text] = candidate
