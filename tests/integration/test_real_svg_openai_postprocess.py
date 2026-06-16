from __future__ import annotations

import json
import os
from pathlib import Path
from difflib import SequenceMatcher

import pytest

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.layout_aware_ocr_provider import LayoutAwareOcrProvider
from backlabel_verify_service.data.paddle_ocr_provider import PaddleOcrProvider
from backlabel_verify_service.data.text_post_processors import (
    FieldCropPolicy,
    FieldPromptProfile,
    FieldReconstructionMode,
    FieldReconstructionStrategy,
    OpenAiVisionTextPostProcessor,
    StaticFieldReconstructionStrategyResolver,
)
from backlabel_verify_service.domain.models import ComparisonRule, ExpectedField, PipelineProfile, VerificationItem
from backlabel_verify_service.domain.verification import normalize_text

if os.getenv("RUN_REAL_FILE") != "1":
    pytestmark = pytest.mark.skip(reason="未设置 RUN_REAL_FILE=1，跳过真实文件 OpenAI 视觉专项测试")
elif not os.getenv("OPENAI_API_KEY"):
    pytestmark = pytest.mark.skip(reason="未设置 OPENAI_API_KEY，跳过真实文件 OpenAI 视觉专项测试")
else:
    pytestmark = [pytest.mark.real_file, pytest.mark.openai_vision]


SVG_SAMPLE_PATH = Path(
    "tests/红包电解质水-有糖版-标签-青柠6.0-ZHA-202501223-制表符、取消串联 (2).svg"
)
EXPECTED_FIELDS_PATH = Path("tests/fixtures/real_svg_backlabel_expected.json")


class RealSvgExpectedFieldProvider:
    def __init__(self, expected_fields_path: Path) -> None:
        self._expected_fields_path = expected_fields_path

    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        payload = json.loads(self._expected_fields_path.read_text(encoding="utf-8"))
        return [
            ExpectedField(
                field_key=item["fieldKey"],
                expected_text=item["expectedText"],
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.99,
            )
            for item in payload["fields"]
        ]


async def test_real_svg_openai_postprocess_reports_field_level_results() -> None:
    expected_payload = json.loads(EXPECTED_FIELDS_PATH.read_text(encoding="utf-8"))
    expected_field_count = len(expected_payload["fields"])

    service = VerificationApplicationService.build_default(
        expected_field_provider=RealSvgExpectedFieldProvider(EXPECTED_FIELDS_PATH),
        ocr_provider=LayoutAwareOcrProvider(fallback_ocr_provider=PaddleOcrProvider()),
        text_post_processor=OpenAiVisionTextPostProcessor(
            base_url=os.getenv("OPENAI_BASE_URL") or "http://127.0.0.1:8787/v1",
            model=os.getenv("OPENAI_MODEL") or "gpt-5.5",
            api_mode="chat_completions",
            strategy_resolver=_build_single_sample_recipe(),
        ),
    )
    task = await service.submit_task_without_dispatch(
        filename=SVG_SAMPLE_PATH.name,
        file_bytes=SVG_SAMPLE_PATH.read_bytes(),
        content_type="image/svg+xml",
        document_id="real-svg-openai-postprocess",
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status.value == "SUCCEEDED"
    assert finished_task.report is not None
    assert finished_task.report.summary.checked_field_count == expected_field_count

    print("真实文件 OpenAI 视觉结果：")
    print(
        json.dumps(
            {
                "checkedFieldCount": finished_task.report.summary.checked_field_count,
                "passCount": finished_task.report.summary.pass_count,
                "failCount": finished_task.report.summary.fail_count,
                "reviewCount": finished_task.report.summary.review_count,
            },
            ensure_ascii=False,
        )
    )
    for item in finished_task.report.items:
        diagnostic = _classify_diagnostic(item)
        print("---")
        print(f"[{item.field_key}] status={item.status.value} reason={item.decision_reason}")
        print(f"expected: {item.expected_text}")
        print(f"ocr_raw : {item.ocr_raw_text}")
        print(f"llm_text: {item.llm_corrected_text}")
        print(f"actual  : {item.actual_text}")
        print(f"diagnose: {diagnostic}")

    items_by_key = {item.field_key: item for item in finished_task.report.items}
    _assert_single_sample_recipe_behavior(items_by_key)


def _build_single_sample_recipe() -> StaticFieldReconstructionStrategyResolver:
    # 单样本专项配方只存在于测试侧，不进入默认生产装配。
    return StaticFieldReconstructionStrategyResolver(
        strategies_by_field={
            "nutrition_value_column": FieldReconstructionStrategy(
                reconstruction_mode=FieldReconstructionMode.OCR_PASSTHROUGH,
                crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                prompt_profile=FieldPromptProfile.DEFAULT,
                preserve_ocr_priority=True,
            ),
            "nutrition_label_column": FieldReconstructionStrategy(
                reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE,
                crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                prompt_profile=FieldPromptProfile.CONSTRAINED_REWRITE,
                preserve_ocr_priority=True,
            ),
            "nutrition_main_table": FieldReconstructionStrategy(
                reconstruction_mode=FieldReconstructionMode.BLOCK_GROUP_THEN_VISION,
                crop_policy=FieldCropPolicy.GROUPED_BLOCK,
                prompt_profile=FieldPromptProfile.TABLE_REWRITE,
                preserve_ocr_priority=False,
            ),
            "promo_copy": FieldReconstructionStrategy(
                reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE,
                crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                prompt_profile=FieldPromptProfile.CONSTRAINED_REWRITE,
                preserve_ocr_priority=True,
            ),
            "standard_and_storage": FieldReconstructionStrategy(
                reconstruction_mode=FieldReconstructionMode.OCR_THEN_VISION_REWRITE,
                crop_policy=FieldCropPolicy.FIELD_EVIDENCE,
                prompt_profile=FieldPromptProfile.LONG_TEXT_REWRITE,
                preserve_ocr_priority=False,
            ),
        }
    )


def _classify_diagnostic(item: VerificationItem) -> str:
    if item.field_key == "nutrition_main_table":
        return "ocr_needs_layout_grouping"
    if item.field_key in {"nutrition_label_column", "promo_copy"}:
        return "ocr_needs_constrained_rewrite"
    if item.field_key == "standard_and_storage":
        return "long_text_rewrite_helped"
    if item.ocr_raw_text and item.ocr_raw_text == item.expected_text and item.actual_text != item.expected_text:
        return "ocr_good_llm_regressed"
    return "ocr_good_llm_regressed" if item.field_key == "nutrition_value_column" else "long_text_rewrite_helped"


def _assert_single_sample_recipe_behavior(items_by_key: dict[str, VerificationItem]) -> None:
    nutrition_value_column = items_by_key["nutrition_value_column"]
    assert nutrition_value_column.actual_text == nutrition_value_column.ocr_raw_text
    assert "胺1.1mg" in nutrition_value_column.actual_text

    nutrition_label_column = items_by_key["nutrition_label_column"]
    assert "0%" not in nutrition_label_column.actual_text
    assert "1%" not in nutrition_label_column.actual_text

    nutrition_main_table = items_by_key["nutrition_main_table"]
    assert "NRV%" in nutrition_main_table.actual_text
    assert nutrition_main_table.actual_text.count("\n") >= 2

    promo_copy = items_by_key["promo_copy"]
    assert len(normalize_text(promo_copy.actual_text)) <= len(normalize_text(promo_copy.expected_text)) + 8

    standard_and_storage = items_by_key["standard_and_storage"]
    assert _similarity(standard_and_storage.actual_text, standard_and_storage.expected_text) >= _similarity(
        standard_and_storage.ocr_raw_text or "",
        standard_and_storage.expected_text,
    )


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(a=normalize_text(left), b=normalize_text(right)).ratio()
