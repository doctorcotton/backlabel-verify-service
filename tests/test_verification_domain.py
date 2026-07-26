import backlabel_verify_service.domain.models as domain_models
import backlabel_verify_service.domain.verification as verification
from backlabel_verify_service.domain.models import (
    BoundingBox,
    CanonicalExtractionItem,
    ComparisonRule,
    ExpectedField,
    FieldVerificationResult,
    PipelineProfile,
    VerificationResult,
    VerificationStatus,
    VerificationSummary,
    VisualEvidenceLevel,
    VisualEvidenceStatus,
    VisualFieldEvidence,
    VisualVerificationResult,
)
from backlabel_verify_service.domain.verification import (
    apply_deterministic_visual_gate,
    compare_extractions,
    normalize_text,
)


def test_compare_extractions_returns_pass_for_exact_match() -> None:
    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="饮用水，白砂糖",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="ingredients",
            text="饮用水，白砂糖",
            confidence=0.99,
            provider_name="mock-ocr",
            pipeline_profile=PipelineProfile.OCR_ONLY,
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.status == "PASS"
    assert report.summary.pass_count == 1
    assert report.items[0].status == "PASS"
    assert report.items[0].diffs == []
    assert report.items[0].matched_rule == "exact_match"
    assert report.items[0].recognized_text == "饮用水，白砂糖"
    assert report.items[0].mismatch_location is None


def test_deterministic_gate_requires_semantic_exact_and_outline_match() -> None:
    result = VerificationResult(
        status=VerificationStatus.PASS,
        summary=VerificationSummary(checked_field_count=1, pass_count=1, fail_count=0, review_count=0),
        items=[
            FieldVerificationResult(
                field_key="code",
                expected_text="A0",
                actual_text="A0",
                status=VerificationStatus.PASS,
                matched_rule="verbatim_match",
                decision_reason="exact_text_matched",
            )
        ],
    )
    visual = VisualVerificationResult(
        evidence_level=VisualEvidenceLevel.PROFILE_ASSISTED,
        fields=[
            VisualFieldEvidence(
                field_key="code",
                status=VisualEvidenceStatus.MATCH_EVIDENCE,
                evidence_level=VisualEvidenceLevel.PROFILE_ASSISTED,
                decision_reason="all_outline_glyphs_match_expected_text",
                bounding_box=None,
            )
        ],
    )

    apply_deterministic_visual_gate(result, visual_evidence=visual)

    assert result.status == "PASS"
    assert result.items[0].decision_reason == "semantic_exact_and_outline_match"


def test_deterministic_outline_mismatch_forces_fail_even_when_ocr_matches() -> None:
    result = VerificationResult(
        status=VerificationStatus.PASS,
        summary=VerificationSummary(checked_field_count=1, pass_count=1, fail_count=0, review_count=0),
        items=[
            FieldVerificationResult(
                field_key="code",
                expected_text="A0",
                actual_text="A0",
                status=VerificationStatus.PASS,
                matched_rule="verbatim_match",
                decision_reason="exact_text_matched",
            )
        ],
    )
    visual = VisualVerificationResult(
        evidence_level=VisualEvidenceLevel.PROFILE_ASSISTED,
        fields=[
            VisualFieldEvidence(
                field_key="code",
                status=VisualEvidenceStatus.MISMATCH_EVIDENCE,
                evidence_level=VisualEvidenceLevel.PROFILE_ASSISTED,
                decision_reason="all_outline_glyphs_known_but_text_differs",
                bounding_box=None,
            )
        ],
    )

    apply_deterministic_visual_gate(result, visual_evidence=visual)

    assert result.status == "FAIL"
    assert result.items[0].decision_reason == "deterministic_outline_mismatch"


def test_normalize_text_handles_whitespace_and_full_width_punctuation() -> None:
    assert normalize_text("  配料： 白砂糖　，食用盐  ") == "配料:白砂糖,食用盐"


def test_compare_extractions_returns_pass_after_normalization() -> None:
    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="配料：白砂糖，食用盐",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="ingredients",
            text=" 配料: 白砂糖, 食用盐 ",
            confidence=0.99,
            provider_name="mock-ocr",
            pipeline_profile=PipelineProfile.OCR_ONLY,
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.status == "PASS"
    assert report.items[0].decision_reason == "normalized_text_matched"


def test_compare_extractions_verbatim_match_rejects_normalized_only_match() -> None:
    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="配料：白砂糖，食用盐",
            comparison_rule=ComparisonRule.VERBATIM_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="ingredients",
            text=" 配料: 白砂糖, 食用盐 ",
            confidence=0.99,
            provider_name="mock-ocr",
            pipeline_profile=PipelineProfile.OCR_ONLY,
            evidence_bbox=BoundingBox(left=1, top=2, width=30, height=8),
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.status == "FAIL"
    assert report.items[0].status == "FAIL"
    assert report.items[0].matched_rule == "verbatim_match"
    assert report.items[0].recognized_text == " 配料: 白砂糖, 食用盐 "
    assert report.items[0].mismatch_location is not None
    assert report.items[0].mismatch_location.bounding_box == BoundingBox(left=1, top=2, width=30, height=8)


def test_compare_extractions_returns_fail_for_single_character_difference() -> None:
    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="饮用水，白砂糖",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="ingredients",
            text="饮用水，白砂唐",
            confidence=0.99,
            provider_name="mock-ocr",
            pipeline_profile=PipelineProfile.OCR_ONLY,
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.status == "FAIL"
    assert report.summary.fail_count == 1
    assert report.items[0].status == "FAIL"
    assert report.items[0].diffs == [
        {
            "type": "replace",
            "expectedText": "糖",
            "actualText": "唐",
            "expectedStart": 6,
            "expectedEnd": 7,
            "actualStart": 6,
            "actualEnd": 7,
        }
    ]
    assert report.items[0].decision_reason == "text_mismatch_with_high_confidence"
    assert report.items[0].recognized_text == "饮用水，白砂唐"
    assert report.items[0].mismatch_location is not None
    assert report.items[0].mismatch_location.diff_spans == report.items[0].diffs


def test_compare_extractions_returns_review_for_low_confidence_mismatch() -> None:
    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="饮用水，白砂糖",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="ingredients",
            text="饮用水，白砂唐",
            confidence=0.42,
            provider_name="mock-vlm",
            pipeline_profile=PipelineProfile.VLM_ONLY,
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.status == "REVIEW"
    assert report.summary.review_count == 1
    assert report.items[0].status == "REVIEW"
    assert report.items[0].diffs == [
        {
            "type": "replace",
            "expectedText": "糖",
            "actualText": "唐",
            "expectedStart": 6,
            "expectedEnd": 7,
            "actualStart": 6,
            "actualEnd": 7,
        }
    ]
    assert report.items[0].decision_reason == "text_mismatch_but_low_confidence"


def test_compare_extractions_returns_fail_for_missing_field() -> None:
    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="饮用水，白砂糖",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=[])

    assert report.status == "FAIL"
    assert report.items[0].status == "FAIL"
    assert report.items[0].matched_rule == "missing_as_fail"
    assert report.items[0].decision_reason == "expected_field_missing"
    assert report.items[0].recognized_text == ""
    assert report.items[0].mismatch_location is None


def test_project_text_lines_selects_best_match_and_preserves_bbox() -> None:
    recognized_text_line_cls = getattr(domain_models, "RecognizedTextLine", None)
    project_fn = getattr(verification, "project_text_lines_to_extractions", None)

    assert recognized_text_line_cls is not None
    assert project_fn is not None

    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="饮用水，白砂糖",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    recognized_lines = [
        recognized_text_line_cls(
            text="净含量 500ml",
            confidence=0.97,
            provider_name="paddleocr-ppocrv5-server",
            bounding_box=BoundingBox(left=4, top=6, width=40, height=10),
            polygon=((4, 6), (44, 6), (44, 16), (4, 16)),
        ),
        recognized_text_line_cls(
            text="饮用水，白砂唐",
            confidence=0.91,
            provider_name="paddleocr-ppocrv5-server",
            bounding_box=BoundingBox(left=12, top=30, width=88, height=18),
            polygon=((12, 30), (100, 30), (100, 48), (12, 48)),
        ),
    ]

    items = project_fn(
        expected_fields=expected_fields,
        recognized_lines=recognized_lines,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        source_stage="extract",
    )

    assert len(items) == 1
    assert items[0].field_key == "ingredients"
    assert items[0].text == "饮用水，白砂唐"
    assert items[0].ocr_raw_text == "饮用水，白砂唐"
    assert items[0].provider_name == "paddleocr-ppocrv5-server"
    assert items[0].confidence == 0.91
    assert items[0].evidence_bbox == BoundingBox(left=12, top=30, width=88, height=18)


def test_project_text_lines_can_merge_consecutive_lines_for_long_field() -> None:
    recognized_text_line_cls = getattr(domain_models, "RecognizedTextLine", None)
    project_fn = getattr(verification, "project_text_lines_to_extractions", None)

    assert recognized_text_line_cls is not None
    assert project_fn is not None

    expected_fields = [
        ExpectedField(
            field_key="ingredients",
            expected_text="配料：饮用水\n白砂糖",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    recognized_lines = [
        recognized_text_line_cls(
            text="配料：饮用水",
            confidence=0.96,
            provider_name="paddleocr-ppocrv5-server",
            bounding_box=BoundingBox(left=10, top=20, width=60, height=12),
            polygon=((10, 20), (70, 20), (70, 32), (10, 32)),
        ),
        recognized_text_line_cls(
            text="白砂糖",
            confidence=0.97,
            provider_name="paddleocr-ppocrv5-server",
            bounding_box=BoundingBox(left=10, top=35, width=36, height=12),
            polygon=((10, 35), (46, 35), (46, 47), (10, 47)),
        ),
    ]

    items = project_fn(
        expected_fields=expected_fields,
        recognized_lines=recognized_lines,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        source_stage="extract",
    )

    assert len(items) == 1
    assert items[0].text == "配料：饮用水\n白砂糖"
    assert items[0].evidence_bbox == BoundingBox(left=10, top=20, width=60, height=27)


def test_project_text_lines_does_not_match_barcode_field_to_non_digit_text() -> None:
    recognized_text_line_cls = getattr(domain_models, "RecognizedTextLine", None)
    project_fn = getattr(verification, "project_text_lines_to_extractions", None)

    assert recognized_text_line_cls is not None
    assert project_fn is not None

    expected_fields = [
        ExpectedField(
            field_key="barcode_digits",
            expected_text="6937003766315",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.99,
        )
    ]
    recognized_lines = [
        recognized_text_line_cls(
            text="饮用水，白砂唐",
            confidence=0.93,
            provider_name="paddleocr-ppocrv5-server",
            bounding_box=BoundingBox(left=12, top=30, width=88, height=18),
            polygon=((12, 30), (100, 30), (100, 48), (12, 48)),
        ),
    ]

    items = project_fn(
        expected_fields=expected_fields,
        recognized_lines=recognized_lines,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        source_stage="extract",
    )

    assert items == []


def test_compare_extractions_reports_insert_diff_span() -> None:
    expected_fields = [
        ExpectedField(
            field_key="code",
            expected_text="abc",
            comparison_rule=ComparisonRule.VERBATIM_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="code",
            text="abxc",
            confidence=0.99,
            provider_name="mock-ocr",
            pipeline_profile=PipelineProfile.OCR_ONLY,
            evidence_bbox=BoundingBox(left=1, top=2, width=10, height=8),
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.items[0].diffs == [
        {
            "type": "insert",
            "expectedText": "",
            "actualText": "x",
            "expectedStart": 2,
            "expectedEnd": 2,
            "actualStart": 2,
            "actualEnd": 3,
        }
    ]
    assert report.items[0].mismatch_location is not None
    assert report.items[0].mismatch_location.diff_spans == report.items[0].diffs


def test_compare_extractions_reports_delete_diff_span() -> None:
    expected_fields = [
        ExpectedField(
            field_key="code",
            expected_text="abc",
            comparison_rule=ComparisonRule.VERBATIM_MATCH,
            review_confidence_threshold=0.6,
        )
    ]
    extraction_items = [
        CanonicalExtractionItem(
            field_key="code",
            text="ac",
            confidence=0.99,
            provider_name="mock-ocr",
            pipeline_profile=PipelineProfile.OCR_ONLY,
            evidence_bbox=BoundingBox(left=1, top=2, width=10, height=8),
        )
    ]

    report = compare_extractions(expected_fields=expected_fields, extraction_items=extraction_items)

    assert report.items[0].diffs == [
        {
            "type": "delete",
            "expectedText": "b",
            "actualText": "",
            "expectedStart": 1,
            "expectedEnd": 2,
            "actualStart": 1,
            "actualEnd": 1,
        }
    ]
    assert report.items[0].mismatch_location is not None
    assert report.items[0].mismatch_location.diff_spans == report.items[0].diffs
