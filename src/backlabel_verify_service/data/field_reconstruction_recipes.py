from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.data.text_post_processors import (
    FieldCropPolicy,
    FieldPromptProfile,
    FieldReconstructionMode,
    FieldReconstructionStrategy,
    StaticFieldReconstructionStrategyResolver,
)

REAL_SVG_BACKLABEL_TEMPLATE_ID = "real_svg_backlabel"


def build_real_svg_backlabel_strategies() -> dict[str, FieldReconstructionStrategy]:
    passthrough = FieldReconstructionStrategy(
        reconstruction_mode=FieldReconstructionMode.OCR_PASSTHROUGH,
        crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
        prompt_profile=FieldPromptProfile.DEFAULT,
        preserve_ocr_priority=True,
    )
    constrained = FieldReconstructionStrategy(
        reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE,
        crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
        prompt_profile=FieldPromptProfile.CONSTRAINED_REWRITE,
        preserve_ocr_priority=True,
    )
    return {
        "ingredients": passthrough,
        "nutrition_value_column": passthrough,
        "nutrition_label_column": constrained,
        "nutrition_main_table": FieldReconstructionStrategy(
            reconstruction_mode=FieldReconstructionMode.BLOCK_GROUP_THEN_VISION,
            crop_policy=FieldCropPolicy.GROUPED_BLOCK,
            prompt_profile=FieldPromptProfile.TABLE_REWRITE,
            preserve_ocr_priority=False,
        ),
        "promo_copy": constrained,
        "standard_and_storage": FieldReconstructionStrategy(
            reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_REWRITE,
            crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
            prompt_profile=FieldPromptProfile.LONG_TEXT_REWRITE,
            preserve_ocr_priority=False,
        ),
    }


def build_field_type_default_strategies() -> dict[str, FieldReconstructionStrategy]:
    passthrough = FieldReconstructionStrategy(
        reconstruction_mode=FieldReconstructionMode.OCR_PASSTHROUGH,
        crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
        prompt_profile=FieldPromptProfile.DEFAULT,
        preserve_ocr_priority=True,
    )
    constrained = FieldReconstructionStrategy(
        reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE,
        crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
        prompt_profile=FieldPromptProfile.CONSTRAINED_REWRITE,
        preserve_ocr_priority=True,
    )
    return {
        "ingredients": passthrough,
        "nutrition_nrv": passthrough,
        "nutrition_value_column": passthrough,
        "nutrition_label_column": constrained,
        "nutrition_main_table": FieldReconstructionStrategy(
            reconstruction_mode=FieldReconstructionMode.BLOCK_GROUP_THEN_VISION,
            crop_policy=FieldCropPolicy.GROUPED_BLOCK,
            prompt_profile=FieldPromptProfile.TABLE_REWRITE,
            preserve_ocr_priority=False,
        ),
        "promo_copy": constrained,
        "standard_and_storage": FieldReconstructionStrategy(
            reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_REWRITE,
            crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
            prompt_profile=FieldPromptProfile.LONG_TEXT_REWRITE,
            preserve_ocr_priority=False,
        ),
    }


_TEMPLATE_STRATEGIES: dict[str, dict[str, FieldReconstructionStrategy]] = {
    REAL_SVG_BACKLABEL_TEMPLATE_ID: build_real_svg_backlabel_strategies(),
}


class TemplateFieldReconstructionStrategyResolver:
    def __init__(
        self,
        *,
        template_strategies: dict[str, dict[str, FieldReconstructionStrategy]] | None = None,
        field_type_strategies: dict[str, FieldReconstructionStrategy] | None = None,
        default_strategy: FieldReconstructionStrategy | None = None,
    ) -> None:
        self._template_strategies = {
            template_id: dict(strategies)
            for template_id, strategies in (template_strategies or _TEMPLATE_STRATEGIES).items()
        }
        self._field_type_strategies = dict(field_type_strategies or build_field_type_default_strategies())
        self._default_strategy = default_strategy or FieldReconstructionStrategy()

    def resolve(
        self,
        *,
        field_key: str,
        context: PipelineContext,
    ) -> FieldReconstructionStrategy:
        if context.template_id:
            template_strategy = self._template_strategies.get(context.template_id, {}).get(field_key)
            if template_strategy is not None:
                return template_strategy
        field_type_strategy = self._field_type_strategies.get(field_key)
        if field_type_strategy is not None:
            return field_type_strategy
        return self._default_strategy


def build_default_field_reconstruction_strategy_resolver() -> TemplateFieldReconstructionStrategyResolver:
    return TemplateFieldReconstructionStrategyResolver()


def build_real_svg_backlabel_strategy_resolver() -> StaticFieldReconstructionStrategyResolver:
    return StaticFieldReconstructionStrategyResolver(
        strategies_by_field=build_real_svg_backlabel_strategies(),
    )
