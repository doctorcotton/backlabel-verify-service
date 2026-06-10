from backlabel_verify_service.domain.models import CanonicalExtractionItem, ExpectedField, PipelineProfile
from backlabel_verify_service.domain.verification import compare_extractions


def test_compare_extractions_returns_pass_for_exact_match() -> None:
    expected_fields = [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")]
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


def test_compare_extractions_returns_fail_for_single_character_difference() -> None:
    expected_fields = [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")]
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
    assert report.items[0].diffs == [{"type": "replace", "expected": "糖", "actual": "唐"}]


def test_compare_extractions_returns_review_for_low_confidence_mismatch() -> None:
    expected_fields = [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")]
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
    assert report.items[0].diffs == [{"type": "replace", "expected": "糖", "actual": "唐"}]
