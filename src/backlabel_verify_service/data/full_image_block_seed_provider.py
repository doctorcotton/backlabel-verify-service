from __future__ import annotations

import io
import json

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import (
    BoundingBox,
    OcrProviderResult,
    RecognizedTextLine,
)


class FullImageBlockSeedProvider:
    """为共识转写提供整图块，不执行本地文字识别。"""

    provider_name = "full-image-block-seed"
    model_profile = "full-image"

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        width, height = self._read_image_size(context.file_bytes)
        bounding_box = BoundingBox(
            left=0,
            top=0,
            width=float(width),
            height=float(height),
        )
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="",
                    confidence=0.0,
                    provider_name=self.provider_name,
                    bounding_box=bounding_box,
                    polygon=(
                        (0.0, 0.0),
                        (float(width), 0.0),
                        (float(width), float(height)),
                        (0.0, float(height)),
                    ),
                )
            ],
            artifact_json=json.dumps(
                {
                    "provider": self.provider_name,
                    "mode": "full_image",
                    "width": width,
                    "height": height,
                },
                ensure_ascii=False,
            ),
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": 0.0,
                "recognitionPerformed": False,
            },
        )

    def _read_image_size(self, file_bytes: bytes) -> tuple[int, int]:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(file_bytes)) as image:
                return image.size
        except Exception as error:
            raise RuntimeError("无法读取共识转写输入图片尺寸") from error
