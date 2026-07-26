from __future__ import annotations

import io
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from backlabel_verify_service.application.models import VisionModelRequest
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.ports import VisionModelClient
from backlabel_verify_service.data.openai_compatible_vision_client import (
    OpenAiCompatibleVisionModelClient,
)
from backlabel_verify_service.domain.field_column_projection import (
    NutritionColumnRole,
    filter_lines_within_column_band,
    infer_nutrition_column_role,
    looks_like_shelf_life_line,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    RecognizedTextLine,
    TextPostProcessResult,
)


class FieldReconstructionMode(StrEnum):
    OCR_PASSTHROUGH = "ocr_passthrough"
    OCR_THEN_VISION_REWRITE = "ocr_then_vision_rewrite"
    OCR_THEN_VISION_CONSTRAINED_REWRITE = "ocr_then_vision_constrained_rewrite"
    BLOCK_GROUP_THEN_VISION = "block_group_then_vision"


class FieldCropPolicy(StrEnum):
    FIELD_EVIDENCE = "field_evidence"
    GROUPED_BLOCK = "grouped_block"
    FULL_IMAGE = "full_image"


class FieldPromptProfile(StrEnum):
    DEFAULT = "default"
    CONSTRAINED_REWRITE = "constrained_rewrite"
    LONG_TEXT_REWRITE = "long_text_rewrite"
    TABLE_REWRITE = "table_rewrite"


@dataclass(slots=True, frozen=True)
class FieldReconstructionStrategy:
    # 通用策略只描述“怎么重建”，不承载任何样本语义。
    reconstruction_mode: FieldReconstructionMode = FieldReconstructionMode.OCR_THEN_VISION_REWRITE
    crop_policy: FieldCropPolicy = FieldCropPolicy.FIELD_EVIDENCE
    prompt_profile: FieldPromptProfile = FieldPromptProfile.DEFAULT
    preserve_ocr_priority: bool = False


@dataclass(slots=True, frozen=True)
class FieldCropAttempt:
    # 重试时逐步收紧裁图，优先减少旁边列和无关噪声。
    padding_ratio_x: float
    padding_ratio_y: float
    min_padding_px: int


class FieldReconstructionStrategyResolver(Protocol):
    def resolve(
        self,
        *,
        field_key: str,
        context: PipelineContext,
    ) -> FieldReconstructionStrategy: ...


class StaticFieldReconstructionStrategyResolver:
    # 测试专用配方先用静态映射承载，后续如要接别的来源可继续替换实现。
    def __init__(
        self,
        *,
        strategies_by_field: dict[str, FieldReconstructionStrategy] | None = None,
        default_strategy: FieldReconstructionStrategy | None = None,
    ) -> None:
        self._strategies_by_field = dict(strategies_by_field or {})
        self._default_strategy = default_strategy or FieldReconstructionStrategy()

    def resolve(
        self,
        *,
        field_key: str,
        context: PipelineContext,
    ) -> FieldReconstructionStrategy:
        del context
        return self._strategies_by_field.get(field_key, self._default_strategy)


class MockTextPostProcessor:
    # 首期先保留轻量纠错占位，后续替换成真实 LLM 时不动 OCR 侧代码。
    provider_name = "mock-llm"

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult:
        del field_key, ocr_confidence, evidence_bbox, context, recognized_lines
        corrected_text = ocr_text.replace("唐", "糖")
        return TextPostProcessResult(
            text=corrected_text,
            confidence=0.98 if corrected_text != ocr_text else 0.96,
            provider_name=self.provider_name,
        )


class OpenAiVisionTextPostProcessor:
    # 后处理只负责字段重建策略和结果解析，具体模型协议交给可替换的 client。
    provider_name = "openai-vision-json"

    def __init__(
        self,
        *,
        model_client: VisionModelClient | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        max_output_tokens: int | None = None,
        api_mode: str | None = None,
        image_input_mode: str | None = None,
        image_url_base: str | None = None,
        image_url_directory: str | None = None,
        strategy_resolver: FieldReconstructionStrategyResolver | None = None,
        crop_attempts: tuple[FieldCropAttempt, ...] | None = None,
        fallback_confidence_cap: float = 0.6,
    ) -> None:
        self._model_client = model_client or OpenAiCompatibleVisionModelClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            api_mode=api_mode,
            image_input_mode=image_input_mode,
            image_url_base=image_url_base,
            image_url_directory=image_url_directory,
        )
        self._strategy_resolver = strategy_resolver or StaticFieldReconstructionStrategyResolver()
        self._crop_attempts = crop_attempts or (
            FieldCropAttempt(padding_ratio_x=0.2, padding_ratio_y=0.25, min_padding_px=12),
            FieldCropAttempt(padding_ratio_x=0.08, padding_ratio_y=0.12, min_padding_px=6),
            FieldCropAttempt(padding_ratio_x=0.02, padding_ratio_y=0.04, min_padding_px=4),
        )
        self._fallback_confidence_cap = fallback_confidence_cap

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult:
        strategy = self._strategy_resolver.resolve(field_key=field_key, context=context)
        if strategy.reconstruction_mode == FieldReconstructionMode.OCR_PASSTHROUGH:
            return TextPostProcessResult(
                text=ocr_text,
                confidence=ocr_confidence,
                provider_name=self.provider_name,
            )

        schema: dict[str, object] = {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["text", "confidence"],
            "additionalProperties": False,
        }
        resolved_bbox = self._resolve_crop_bbox(
            crop_policy=strategy.crop_policy,
            evidence_bbox=evidence_bbox,
            recognized_lines=recognized_lines,
            field_key=field_key,
        )
        prompt_ocr_text = self._build_prompt_ocr_text(
            strategy=strategy,
            ocr_text=ocr_text,
            evidence_bbox=resolved_bbox or evidence_bbox,
            recognized_lines=recognized_lines,
            field_key=field_key,
        )
        system_prompt = self._build_system_prompt(strategy=strategy)
        user_prompt = self._build_user_prompt(
            field_key=field_key,
            strategy=strategy,
            ocr_text=ocr_text,
            prompt_ocr_text=prompt_ocr_text,
        )
        last_timeout_error: TimeoutError | None = None

        crop_attempts = self._crop_attempts if resolved_bbox is not None else (FieldCropAttempt(0.0, 0.0, 0),)
        for attempt in crop_attempts:
            cropped_bytes = self._crop_image_bytes(
                file_bytes=context.file_bytes,
                evidence_bbox=resolved_bbox,
                attempt=attempt,
            )
            try:
                response = await self._model_client.generate_json(
                    VisionModelRequest(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_bytes=cropped_bytes or context.file_bytes,
                        image_mime_type="image/png",
                        json_schema_name="field_correction",
                        json_schema=schema,
                    )
                )
            except TimeoutError as error:
                last_timeout_error = error
                continue
            result = json.loads(response.output_text)
            return TextPostProcessResult(
                text=str(result["text"]),
                confidence=float(result["confidence"]),
                provider_name=self.provider_name,
            )

        if last_timeout_error is not None:
            return TextPostProcessResult(
                text=ocr_text,
                confidence=min(ocr_confidence, self._fallback_confidence_cap),
                provider_name=f"{self.provider_name}:fallback-ocr",
            )
        raise RuntimeError("视觉后处理未生成结果")

    def _build_system_prompt(self, *, strategy: FieldReconstructionStrategy) -> str:
        prompt_parts = [
            "你是包装背标字段重建助手。",
            "请仅根据图片和 OCR 草稿，恢复指定字段的最终文本。",
            "不要补充图片中不存在的字。",
            "保持中文、数字、单位和换行。",
        ]
        if strategy.preserve_ocr_priority:
            prompt_parts.append("OCR 已经明确的字符优先保留，只有图片能明确证明 OCR 有误时才改动。")
        if (
            strategy.reconstruction_mode == FieldReconstructionMode.OCR_THEN_VISION_CONSTRAINED_REWRITE
            or strategy.prompt_profile == FieldPromptProfile.CONSTRAINED_REWRITE
        ):
            prompt_parts.append("只能修补 OCR 中已经出现的文本。")
            prompt_parts.append("禁止输出图片中看不到的新数字、新列或新句子。")
            prompt_parts.append("如果 OCR 混入了旁边列、数值列或 NRV 列，请删除这些不属于当前字段的内容。")
        if strategy.prompt_profile == FieldPromptProfile.TABLE_REWRITE:
            prompt_parts.append("如果字段是表格或多行块，请优先保持逐行结构和列顺序。")
            prompt_parts.append("不要输出保质期、贮存条件、生产单位等表外文字。")
        if strategy.prompt_profile == FieldPromptProfile.LONG_TEXT_REWRITE:
            prompt_parts.append("如果字段是长文本，可修复缺字、断行和明显错字，但不能补充外部常识。")
        return "".join(prompt_parts)

    def _build_user_prompt(
        self,
        *,
        field_key: str,
        strategy: FieldReconstructionStrategy,
        ocr_text: str,
        prompt_ocr_text: str,
    ) -> str:
        prompt_lines = [
            f"字段名：{field_key}",
            f"OCR草稿：{ocr_text or '(空)'}",
        ]
        if prompt_ocr_text != ocr_text:
            prompt_lines.append(f"块级候选：{prompt_ocr_text or '(空)'}")
        if strategy.prompt_profile == FieldPromptProfile.TABLE_REWRITE:
            prompt_lines.append("请恢复多行表格文本，按图片中的可见行顺序输出。")
            prompt_lines.append("只保留营养成分表主体，排除保质期和贮存条件等相邻说明。")
        elif strategy.prompt_profile == FieldPromptProfile.LONG_TEXT_REWRITE:
            prompt_lines.append("请只修复可见文本，不要扩写整句。")
        elif strategy.prompt_profile == FieldPromptProfile.CONSTRAINED_REWRITE:
            prompt_lines.append("如果 OCR 草稿混入了右侧数值或百分比，请只保留当前字段框里真正可见的标签文本。")
        prompt_lines.append(
            f"请输出该字段的最终文本：{prompt_ocr_text or '(空)'}；如果看不清，就尽量保留最可信的文本。"
        )
        return "\n".join(prompt_lines)

    def _build_prompt_ocr_text(
        self,
        *,
        strategy: FieldReconstructionStrategy,
        ocr_text: str,
        evidence_bbox: BoundingBox | None,
        recognized_lines: list[RecognizedTextLine],
        field_key: str,
    ) -> str:
        if strategy.reconstruction_mode != FieldReconstructionMode.BLOCK_GROUP_THEN_VISION:
            return ocr_text
        grouped_text = self._build_grouped_block_text(
            evidence_bbox=evidence_bbox,
            recognized_lines=recognized_lines,
            field_key=field_key,
        )
        return grouped_text or ocr_text

    def _resolve_crop_bbox(
        self,
        *,
        crop_policy: FieldCropPolicy,
        evidence_bbox: BoundingBox | None,
        recognized_lines: list[RecognizedTextLine],
        field_key: str,
    ) -> BoundingBox | None:
        if crop_policy == FieldCropPolicy.FULL_IMAGE:
            return None
        if crop_policy != FieldCropPolicy.GROUPED_BLOCK:
            return evidence_bbox
        block_lines = self._select_block_lines(
            evidence_bbox=evidence_bbox,
            recognized_lines=recognized_lines,
            field_key=field_key,
        )
        if not block_lines:
            return evidence_bbox
        return self._merge_bounding_boxes([line.bounding_box for line in block_lines])

    def _build_grouped_block_text(
        self,
        *,
        evidence_bbox: BoundingBox | None,
        recognized_lines: list[RecognizedTextLine],
        field_key: str,
    ) -> str:
        block_lines = self._select_block_lines(
            evidence_bbox=evidence_bbox,
            recognized_lines=recognized_lines,
            field_key=field_key,
        )
        return "\n".join(line.text for line in block_lines if line.text.strip())

    def _select_block_lines(
        self,
        *,
        evidence_bbox: BoundingBox | None,
        recognized_lines: list[RecognizedTextLine],
        field_key: str = "",
    ) -> list[RecognizedTextLine]:
        if evidence_bbox is None:
            return sorted(
                recognized_lines,
                key=lambda line: (line.bounding_box.top, line.bounding_box.left),
            )

        column_scoped_lines = filter_lines_within_column_band(
            anchor_bbox=evidence_bbox,
            recognized_lines=recognized_lines,
        )
        ordered_lines = sorted(
            column_scoped_lines or recognized_lines,
            key=lambda item: (item.bounding_box.top, item.bounding_box.left),
        )
        anchor_lines = [
            line
            for line in ordered_lines
            if self._intersects(evidence_bbox, line.bounding_box)
        ]
        anchor_line = anchor_lines[0] if anchor_lines else None
        max_downward_span = max(evidence_bbox.height * 4.5, 96.0)
        anchor_bottom = evidence_bbox.top + evidence_bbox.height
        table_field = infer_nutrition_column_role(field_key) == NutritionColumnRole.TABLE

        grouped_lines: list[RecognizedTextLine] = []
        previous_line: RecognizedTextLine | None = None
        for line in ordered_lines:
            if looks_like_shelf_life_line(line.text):
                continue
            if line.bounding_box.top > anchor_bottom + max_downward_span:
                continue
            if anchor_line is not None and line.bounding_box.top + line.bounding_box.height < anchor_line.bounding_box.top - max(
                12.0,
                evidence_bbox.height * 0.35,
            ):
                continue
            if previous_line is not None:
                gap = line.bounding_box.top - (
                    previous_line.bounding_box.top + previous_line.bounding_box.height
                )
                if gap > max(previous_line.bounding_box.height, line.bounding_box.height) * 2.2:
                    if table_field or grouped_lines:
                        break
            grouped_lines.append(line)
            previous_line = line
        return grouped_lines or anchor_lines or ordered_lines[:1]

    def _intersects(self, outer_box: BoundingBox, inner_box: BoundingBox) -> bool:
        outer_right = outer_box.left + outer_box.width
        outer_bottom = outer_box.top + outer_box.height
        inner_right = inner_box.left + inner_box.width
        inner_bottom = inner_box.top + inner_box.height
        return not (
            inner_right < outer_box.left
            or inner_box.left > outer_right
            or inner_bottom < outer_box.top
            or inner_box.top > outer_bottom
        )

    def _merge_bounding_boxes(self, boxes: list[BoundingBox]) -> BoundingBox:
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

    def _crop_image_bytes(
        self,
        *,
        file_bytes: bytes,
        evidence_bbox: BoundingBox | None,
        attempt: FieldCropAttempt,
    ) -> bytes | None:
        if evidence_bbox is None:
            return None
        try:
            from PIL import Image
        except ImportError:
            return None
        try:
            image = Image.open(io.BytesIO(file_bytes))
        except Exception:
            return None

        padding_x = max(attempt.min_padding_px, int(evidence_bbox.width * attempt.padding_ratio_x))
        padding_y = max(attempt.min_padding_px, int(evidence_bbox.height * attempt.padding_ratio_y))
        left = max(0, int(evidence_bbox.left - padding_x))
        top = max(0, int(evidence_bbox.top - padding_y))
        right = min(image.width, int(evidence_bbox.left + evidence_bbox.width + padding_x))
        bottom = min(image.height, int(evidence_bbox.top + evidence_bbox.height + padding_y))
        cropped = image.crop((left, top, right, bottom))
        with io.BytesIO() as output:
            cropped.save(output, format="PNG")
            return output.getvalue()
