from __future__ import annotations

from backlabel_verify_service.domain.field_column_projection import (
    cluster_lines_by_x_axis,
    filter_lines_for_nutrition_field,
    infer_nutrition_column_role,
    looks_like_shelf_life_line,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedField,
    RecognizedTextLine,
)
from backlabel_verify_service.domain.verification import (
    project_text_lines_to_extractions,
)


def test_infer_nutrition_column_role() -> None:
    assert infer_nutrition_column_role("nutrition_label_column") is not None
    assert infer_nutrition_column_role("nutrition_value_column") is not None
    assert infer_nutrition_column_role("nutrition_nrv") is not None
    assert infer_nutrition_column_role("ingredients") is None


def test_cluster_lines_by_x_axis_groups_three_columns() -> None:
    lines = [
        _line("——糖", left=10),
        _line("4.7g", left=90),
        _line("1%", left=170),
    ]

    clusters = cluster_lines_by_x_axis(lines)

    assert len(clusters) == 3


def test_filter_lines_for_nutrition_field_selects_value_lines_by_content() -> None:
    lines = [
        _line("——糖", left=10),
        _line("钠", left=12),
        _line("4.7g", left=90),
        _line("24mg", left=92),
        _line("_饱和脂肪", left=90, top=40),
        _line("碳水化合物", left=92, top=52),
        _line("1%", left=170),
    ]

    filtered = filter_lines_for_nutrition_field(
        field_key="nutrition_value_column",
        recognized_lines=lines,
    )

    assert {line.text for line in filtered} == {"4.7g", "24mg"}


def test_filter_lines_for_nutrition_field_selects_middle_column_for_values() -> None:
    lines = [
        _line("——糖", left=10),
        _line("钠", left=12),
        _line("4.7g", left=90),
        _line("24mg", left=92),
        _line("1%", left=170),
    ]

    filtered = filter_lines_for_nutrition_field(
        field_key="nutrition_value_column",
        recognized_lines=lines,
    )

    assert {line.text for line in filtered} == {"4.7g", "24mg"}


def test_filter_lines_for_nutrition_table_excludes_shelf_life() -> None:
    lines = [
        _line("项目 每100mL NRV%", left=10, top=10),
        _line("能量 80kJ 1%", left=10, top=24),
        _line("保质期：12个月", left=10, top=120),
    ]

    filtered = filter_lines_for_nutrition_field(
        field_key="nutrition_main_table",
        recognized_lines=lines,
    )

    assert len(filtered) == 2
    assert all(not looks_like_shelf_life_line(line.text) for line in filtered)


def test_project_text_lines_to_extractions_uses_column_scoped_candidates() -> None:
    lines = [
        _line("——糖", left=10, top=10),
        _line("4.7g", left=90, top=10),
        _line("1%", left=170, top=10),
    ]
    expected_fields = [
        ExpectedField(
            field_key="nutrition_value_column",
            expected_text="4.7g",
            comparison_rule=ComparisonRule.EXACT_MATCH,
            review_confidence_threshold=0.99,
        )
    ]

    items = project_text_lines_to_extractions(
        expected_fields=expected_fields,
        recognized_lines=lines,
        pipeline_profile="ocr_only",
        source_stage="ocr",
    )

    assert len(items) == 1
    assert items[0].text == "4.7g"


def _line(text: str, *, left: float, top: float = 10.0) -> RecognizedTextLine:
    return RecognizedTextLine(
        text=text,
        confidence=0.95,
        provider_name="stub-ocr",
        bounding_box=BoundingBox(left=left, top=top, width=40, height=10),
        polygon=((left, top), (left + 40, top), (left + 40, top + 10), (left, top + 10)),
    )
