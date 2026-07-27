from __future__ import annotations

import io
import math

from PIL import Image

from backlabel_verify_service.application.models import (
    LosslessCropResult,
    RegionCandidate,
)
from backlabel_verify_service.domain.models import BoundingBox


def resolve_bounding_box_to_pixels(
    bbox: BoundingBox,
    *,
    image_width: int,
    image_height: int,
) -> BoundingBox:
    # 定位模型合同固定使用归一化坐标；裁剪和扩边前统一还原，避免混入像素边距后被误判。
    if looks_like_normalized_bounding_box(bbox):
        return BoundingBox(
            left=bbox.left * image_width,
            top=bbox.top * image_height,
            width=bbox.width * image_width,
            height=bbox.height * image_height,
        )
    return bbox


def looks_like_normalized_bounding_box(bbox: BoundingBox) -> bool:
    return (
        0.0 <= bbox.left <= 1.0
        and 0.0 <= bbox.top <= 1.0
        and 0.0 < bbox.width <= 1.0
        and 0.0 < bbox.height <= 1.0
    )


class PillowLosslessRegionCropper:
    provider_name = "pillow-lossless-cropper"

    async def crop(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        candidate: RegionCandidate,
    ) -> LosslessCropResult:
        # 这里只做坐标裁切，不做缩放、增强、压缩，保证给 agent 的是原始像素子区域。
        image = Image.open(io.BytesIO(image_bytes))
        resolved_bbox = self._resolve_bbox(candidate.bounding_box, image.width, image.height)
        left = max(0, math.floor(resolved_bbox.left))
        top = max(0, math.floor(resolved_bbox.top))
        right = min(image.width, math.ceil(resolved_bbox.left + resolved_bbox.width))
        bottom = min(image.height, math.ceil(resolved_bbox.top + resolved_bbox.height))
        if right <= left or bottom <= top:
            raise RuntimeError(f"无效裁切区域: {candidate.candidate_id}")
        cropped = image.crop((left, top, right, bottom))
        output = io.BytesIO()
        cropped.save(output, format="PNG")
        return LosslessCropResult(
            candidate_id=candidate.candidate_id,
            image_bytes=output.getvalue(),
            image_mime_type="image/png",
            width=right - left,
            height=bottom - top,
            bounding_box=BoundingBox(
                left=float(left),
                top=float(top),
                width=float(right - left),
                height=float(bottom - top),
            ),
        )

    def _resolve_bbox(self, bbox: BoundingBox, image_width: int, image_height: int) -> BoundingBox:
        return resolve_bounding_box_to_pixels(
            bbox,
            image_width=image_width,
            image_height=image_height,
        )
