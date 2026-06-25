from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.data.field_reconstruction_recipes import (
    REAL_SVG_BACKLABEL_TEMPLATE_ID,
    TemplateFieldReconstructionStrategyResolver,
    build_default_field_reconstruction_strategy_resolver,
    build_real_svg_backlabel_strategies,
)
from backlabel_verify_service.data.text_post_processors import (
    FieldReconstructionMode,
    FieldReconstructionStrategy,
)
from backlabel_verify_service.domain.models import PipelineProfile


def test_real_svg_backlabel_recipe_marks_ingredients_as_passthrough() -> None:
    strategies = build_real_svg_backlabel_strategies()

    assert strategies["ingredients"].reconstruction_mode == FieldReconstructionMode.OCR_PASSTHROUGH
    assert strategies["ingredients"].preserve_ocr_priority is True


def test_template_resolver_prefers_template_specific_strategy() -> None:
    resolver = build_default_field_reconstruction_strategy_resolver()
    context = _build_context(template_id=REAL_SVG_BACKLABEL_TEMPLATE_ID)

    strategy = resolver.resolve(field_key="ingredients", context=context)

    assert strategy.reconstruction_mode == FieldReconstructionMode.OCR_PASSTHROUGH


def test_template_resolver_falls_back_to_field_type_defaults() -> None:
    resolver = build_default_field_reconstruction_strategy_resolver()
    context = _build_context(template_id=None)

    strategy = resolver.resolve(field_key="nutrition_label_column", context=context)

    assert strategy.reconstruction_mode == FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE


def test_template_resolver_returns_default_for_unknown_field() -> None:
    resolver = TemplateFieldReconstructionStrategyResolver(
        template_strategies={},
        field_type_strategies={},
    )
    context = _build_context(template_id=None)

    strategy = resolver.resolve(field_key="unknown_field", context=context)

    assert strategy == FieldReconstructionStrategy()


def _build_context(*, template_id: str | None) -> PipelineContext:
    return PipelineContext(
        task_id="task-test",
        trace_id="trace-test",
        filename="sample.svg",
        file_bytes=b"svg",
        document_id="doc-test",
        template_id=template_id,
        debug=True,
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        expected_fields=[],
    )
