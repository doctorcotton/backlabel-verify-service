from __future__ import annotations

import io
from dataclasses import replace

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.ports import OcrProvider
from backlabel_verify_service.domain.models import (
    BoundingBox,
    OcrProviderResult,
    RecognizedTextLine,
)


class LayoutAwareOcrProvider:
    # 纯视觉主链路里，先做轻量版面增强，再把结果交给底层 OCR。
    def __init__(self, *, fallback_ocr_provider: OcrProvider) -> None:
        self._fallback_ocr_provider = fallback_ocr_provider
        self.provider_name = fallback_ocr_provider.provider_name
        self.model_profile = fallback_ocr_provider.model_profile

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        prepared = self._prepare_image_bytes(context.file_bytes)
        if prepared is None:
            return await self._fallback_ocr_provider.recognize(context)

        optimized_context = replace(
            context,
            filename="layout-aware.png",
            file_bytes=prepared["file_bytes"],
        )
        ocr_result = await self._fallback_ocr_provider.recognize(optimized_context)
        if (
            prepared["offset_x"] == 0.0
            and prepared["offset_y"] == 0.0
            and prepared["scale"] == 1.0
        ):
            return ocr_result

        transformed_lines = [
            self._restore_line_coordinates(
                line=line,
                offset_x=prepared["offset_x"],
                offset_y=prepared["offset_y"],
                scale=prepared["scale"],
            )
            for line in ocr_result.lines
        ]
        summary = dict(ocr_result.summary)
        summary["layoutAware"] = {
            "offsetX": prepared["offset_x"],
            "offsetY": prepared["offset_y"],
            "scale": prepared["scale"],
        }
        return OcrProviderResult(
            lines=transformed_lines,
            artifact_json=ocr_result.artifact_json,
            summary=summary,
        )

    def _prepare_image_bytes(self, file_bytes: bytes) -> dict[str, float | bytes] | None:
        try:
            from PIL import Image
        except ImportError:
            return None

        try:
            image = Image.open(io.BytesIO(file_bytes))
        except Exception:
            return None

        width, height = image.size
        crop_box = (0, 0, width, height)
        if height > 0 and width / height >= 1.15 and width >= 480:
            crop_box = (int(width * 0.75), 0, width, height)
            image = image.crop(crop_box)

        scale = 1
        longest_side = max(image.size)
        if longest_side < 700:
            scale = 6
        elif longest_side < 1200:
            scale = 4
        elif longest_side < 2000:
            scale = 2
        if scale > 1:
            image = image.resize(
                (image.width * scale, image.height * scale),
                resample=Image.Resampling.LANCZOS,
            )

        with io.BytesIO() as output:
            image.save(output, format="PNG")
            return {
                "file_bytes": output.getvalue(),
                "offset_x": float(crop_box[0]),
                "offset_y": float(crop_box[1]),
                "scale": float(scale),
            }

    def _restore_line_coordinates(
        self,
        *,
        line: RecognizedTextLine,
        offset_x: float,
        offset_y: float,
        scale: float,
    ) -> RecognizedTextLine:
        polygon = tuple(
            (
                offset_x + point[0] / scale,
                offset_y + point[1] / scale,
            )
            for point in line.polygon
        )
        return RecognizedTextLine(
            text=line.text,
            confidence=line.confidence,
            provider_name=line.provider_name,
            bounding_box=BoundingBox(
                left=offset_x + line.bounding_box.left / scale,
                top=offset_y + line.bounding_box.top / scale,
                width=line.bounding_box.width / scale,
                height=line.bounding_box.height / scale,
            ),
            polygon=polygon,
        )
