from __future__ import annotations

import json
import re
from typing import Any

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.ports import OcrProvider
from backlabel_verify_service.domain.models import (
    BoundingBox,
    OcrProviderResult,
    RecognizedTextLine,
)


class SvgContractAwareOcrProvider:
    # 对带文本契约的 SVG，优先直接读结构化文字，避免超小多列排版被 OCR 串列。
    def __init__(self, *, fallback_ocr_provider: OcrProvider) -> None:
        self._fallback_ocr_provider = fallback_ocr_provider
        self.provider_name = fallback_ocr_provider.provider_name
        self.model_profile = fallback_ocr_provider.model_profile

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        structured_result = self._build_structured_result(context)
        if structured_result is not None:
            return structured_result
        return await self._fallback_ocr_provider.recognize(context)

    def _build_structured_result(self, context: PipelineContext) -> OcrProviderResult | None:
        svg_text = self._load_source_svg_text(context)
        if svg_text is None:
            return None

        contract_payload = self._load_contract_payload(svg_text)
        if contract_payload is None:
            return None

        logical_bindings = contract_payload.get("logicalBindings")
        if not isinstance(logical_bindings, list):
            return None

        lines: list[RecognizedTextLine] = []
        artifact_items: list[dict[str, Any]] = []
        for binding in logical_bindings:
            if not isinstance(binding, dict):
                continue
            logical_text = str(binding.get("logicalText", "")).strip()
            bbox_payload = binding.get("bbox")
            bounding_box = self._build_bbox(bbox_payload)
            if not logical_text or bounding_box is None:
                continue
            lines.append(
                RecognizedTextLine(
                    text=logical_text,
                    confidence=1.0,
                    provider_name="svg-text-slot-contract",
                    bounding_box=bounding_box,
                    polygon=(),
                )
            )
            artifact_items.append(
                {
                    "slotId": binding.get("slotId"),
                    "text": logical_text,
                    "bbox": {
                        "left": bounding_box.left,
                        "top": bounding_box.top,
                        "width": bounding_box.width,
                        "height": bounding_box.height,
                    },
                }
            )

        if not lines:
            return None

        lines.sort(key=lambda line: (line.bounding_box.top, line.bounding_box.left))
        return OcrProviderResult(
            lines=lines,
            artifact_json=json.dumps(
                {
                    "provider": "svg-text-slot-contract",
                    "documentId": contract_payload.get("documentId"),
                    "fieldCount": len(lines),
                    "items": artifact_items,
                },
                ensure_ascii=False,
            ),
            summary={
                "modelProfile": "svg-text-slot-contract",
                "lineCount": len(lines),
                "avgConfidence": 1.0,
                "source": "svg_contract",
            },
        )

    def _load_source_svg_text(self, context: PipelineContext) -> str | None:
        source_filename = (context.source_filename or "").lower()
        source_content_type = (context.source_content_type or "").split(";", 1)[0].strip().lower()
        if not (source_filename.endswith(".svg") or source_content_type == "image/svg+xml"):
            return None
        source_file_bytes = context.source_file_bytes
        if source_file_bytes is None:
            return None
        try:
            return source_file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def _load_contract_payload(self, svg_text: str) -> dict[str, Any] | None:
        match = re.search(
            r'<metadata xmlns="" id="pv-text-slot-region-contract">(.*?)</metadata>',
            svg_text,
            re.DOTALL,
        )
        if match is None:
            return None
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def _build_bbox(self, payload: object) -> BoundingBox | None:
        if not isinstance(payload, dict):
            return None
        try:
            return BoundingBox(
                left=float(payload["x"]),
                top=float(payload["y"]),
                width=float(payload["width"]),
                height=float(payload["height"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
