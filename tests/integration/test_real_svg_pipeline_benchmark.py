from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.field_reconstruction_recipes import (
    REAL_SVG_BACKLABEL_TEMPLATE_ID,
    build_default_field_reconstruction_strategy_resolver,
)
from backlabel_verify_service.data.layout_aware_ocr_provider import LayoutAwareOcrProvider
from backlabel_verify_service.data.paddle_ocr_provider import PaddleOcrProvider
from backlabel_verify_service.data.source_document_preprocessor import ResvgSourceDocumentPreprocessor
from backlabel_verify_service.data.text_post_processors import OpenAiVisionTextPostProcessor
from backlabel_verify_service.domain.models import ComparisonRule, ExpectedFieldInput, PipelineProfile, VerificationStatus

if os.getenv("RUN_REAL_FILE") != "1":
    pytestmark = pytest.mark.skip(reason="未设置 RUN_REAL_FILE=1，跳过真实样本双链路对比测试")
elif not (os.getenv("OPENAI_API_KEY") or os.getenv("QWEN_API_KEY")):
    pytestmark = pytest.mark.skip(reason="未设置 OPENAI_API_KEY / QWEN_API_KEY，跳过真实样本双链路对比测试")
else:
    pytestmark = [pytest.mark.real_file, pytest.mark.openai_vision]


SVG_SAMPLE_PATH = Path(
    "tests/红包电解质水-有糖版-标签-青柠6.0-ZHA-202501223-制表符、取消串联 (2).svg"
)
EXPECTED_FIELDS_PATH = Path("tests/fixtures/real_svg_backlabel_expected.json")
REVIEW_FIELD_KEYS = (
    "ingredients",
    "nutrition_label_column",
    "nutrition_main_table",
    "promo_copy",
    "standard_and_storage",
)


def _load_expected_field_inputs() -> list[ExpectedFieldInput]:
    payload = json.loads(EXPECTED_FIELDS_PATH.read_text(encoding="utf-8"))
    return [
        ExpectedFieldInput(
            field_key=item["fieldKey"],
            expected_text=item["expectedText"],
            comparison_rule=ComparisonRule.EXACT_MATCH,
            required=True,
            review_confidence_threshold=0.99,
        )
        for item in payload["fields"]
    ]


async def _rasterize_svg() -> tuple[str, bytes, str]:
    prepared = await ResvgSourceDocumentPreprocessor().preprocess(
        filename=SVG_SAMPLE_PATH.name,
        content_type="image/svg+xml",
        file_bytes=SVG_SAMPLE_PATH.read_bytes(),
    )
    return prepared.filename, prepared.file_bytes, prepared.content_type


async def test_real_svg_pipeline_benchmark_compares_ocr_then_llm_and_agent_block_vlm() -> None:
    # 这里主要沉淀真实样本双链路诊断摘要，不把模型效果阈值写死成门禁。
    expected_field_inputs = _load_expected_field_inputs()
    png_filename, png_bytes, png_content_type = await _rasterize_svg()

    service = VerificationApplicationService.build_default(
        ocr_provider=LayoutAwareOcrProvider(fallback_ocr_provider=PaddleOcrProvider()),
        text_post_processor=OpenAiVisionTextPostProcessor(
            api_key=os.getenv("OPENAI_API_KEY") or os.getenv("QWEN_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("QWEN_BASE_URL"),
            model=os.getenv("OPENAI_MODEL") or os.getenv("QWEN_MODEL"),
            api_mode=os.getenv("OPENAI_API_MODE") or os.getenv("QWEN_API_MODE") or "chat_completions",
            timeout_seconds=float(os.getenv("OPENAI_TIMEOUT_SECONDS") or os.getenv("QWEN_TIMEOUT_SECONDS") or "120"),
            strategy_resolver=build_default_field_reconstruction_strategy_resolver(),
        ),
    )

    ocr_task = await service.submit_task_without_dispatch(
        filename=SVG_SAMPLE_PATH.name,
        file_bytes=SVG_SAMPLE_PATH.read_bytes(),
        content_type="image/svg+xml",
        document_id="real-svg-benchmark-ocr-then-llm",
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        template_id=REAL_SVG_BACKLABEL_TEMPLATE_ID,
        debug=True,
    )
    await service.run_task(ocr_task.task_id)
    ocr_finished = await service.get_task(ocr_task.task_id)
    assert ocr_finished is not None and ocr_finished.report is not None

    block_task = await service.submit_agent_block_verification_task(
        filename=png_filename,
        file_bytes=png_bytes,
        content_type=png_content_type,
        expected_fields=expected_field_inputs,
        document_id="real-svg-benchmark-agent-block",
        debug=True,
    )
    await service.run_task(block_task.task_id)
    block_finished = await service.get_task(block_task.task_id)
    assert block_finished is not None and block_finished.verification is not None

    ocr_items = {item.field_key: item for item in ocr_finished.report.items}
    block_items = {item.field_key: item for item in block_finished.verification.items}

    comparison_rows: list[dict[str, object]] = []
    for field_key in REVIEW_FIELD_KEYS:
        ocr_item = ocr_items[field_key]
        block_item = block_items.get(field_key)
        comparison_rows.append(
            {
                "fieldKey": field_key,
                "ocrThenLlmStatus": ocr_item.status.value,
                "agentBlockStatus": block_item.status.value if block_item is not None else "MISSING",
                "ocrThenLlmReason": ocr_item.decision_reason,
                "agentBlockReason": block_item.decision_reason if block_item is not None else "expected_field_missing",
            }
        )

    print("真实样本双链路对比：")
    print(json.dumps(comparison_rows, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "ocrThenLlm": {
                    "passCount": ocr_finished.report.summary.pass_count,
                    "reviewCount": ocr_finished.report.summary.review_count,
                    "failCount": ocr_finished.report.summary.fail_count,
                },
                "agentBlockVlm": {
                    "passCount": block_finished.verification.summary.pass_count,
                    "reviewCount": block_finished.verification.summary.review_count,
                    "failCount": block_finished.verification.summary.fail_count,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    assert ocr_finished.report.summary.checked_field_count == len(expected_field_inputs)
    assert block_finished.verification.summary.checked_field_count == len(expected_field_inputs)
    assert all(row["ocrThenLlmStatus"] in VerificationStatus.__members__ for row in comparison_rows)
    assert all(row["agentBlockStatus"] in {*VerificationStatus.__members__, "MISSING"} for row in comparison_rows)
