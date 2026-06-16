from __future__ import annotations

import io

from backlabel_verify_service.application.models import (
    BlockCoordinateSpace,
    CroppedBlockImage,
    DocumentBlock,
)
from backlabel_verify_service.application.ports import BlockCropError
from backlabel_verify_service.domain.models import BoundingBox


class PillowBlockCropper:
    # 裁块器只负责坐标归一化、边界裁切和局部增强，不掺入业务判断。
    provider_name = "pillow-block-cropper"

    def __init__(
        self,
        *,
        padding_ratio_x: float = 0.08,
        padding_ratio_y: float = 0.12,
        min_padding_px: int = 8,
        upscale_factor: int = 2,
        contrast_factor: float = 1.0,
    ) -> None:
        self._padding_ratio_x = padding_ratio_x
        self._padding_ratio_y = padding_ratio_y
        self._min_padding_px = min_padding_px
        self._upscale_factor = max(1, upscale_factor)
        self._contrast_factor = contrast_factor

    async def crop(self, *, page_image, block: DocumentBlock) -> CroppedBlockImage:
        try:
            from PIL import Image, ImageEnhance
        except ImportError as error:
            raise BlockCropError("Pillow 依赖未安装，无法执行块裁图") from error

        try:
            image = Image.open(io.BytesIO(page_image.image_bytes))
        except Exception as error:
            raise BlockCropError(f"打开页图失败: {error}") from error

        resolved_bbox = self._resolve_bbox(
            block=block,
            image_width=image.width,
            image_height=image.height,
        )
        padding_x = max(self._min_padding_px, int(resolved_bbox.width * self._padding_ratio_x))
        padding_y = max(self._min_padding_px, int(resolved_bbox.height * self._padding_ratio_y))
        left = max(0, int(resolved_bbox.left - padding_x))
        top = max(0, int(resolved_bbox.top - padding_y))
        right = min(image.width, int(resolved_bbox.left + resolved_bbox.width + padding_x))
        bottom = min(image.height, int(resolved_bbox.top + resolved_bbox.height + padding_y))
        if right <= left or bottom <= top:
            raise BlockCropError(f"块 {block.block_id} 的裁图坐标无效")

        cropped = image.crop((left, top, right, bottom))
        if self._upscale_factor > 1:
            cropped = cropped.resize(
                (cropped.width * self._upscale_factor, cropped.height * self._upscale_factor),
                resample=Image.Resampling.LANCZOS,
            )
        if self._contrast_factor != 1.0:
            cropped = ImageEnhance.Contrast(cropped).enhance(self._contrast_factor)

        output = io.BytesIO()
        cropped.save(output, format="PNG")
        return CroppedBlockImage(
            block_id=block.block_id,
            page_number=page_image.page_number,
            image_bytes=output.getvalue(),
            mime_type="image/png",
            offset_x=float(left),
            offset_y=float(top),
            scale=float(self._upscale_factor),
            original_width=float(right - left),
            original_height=float(bottom - top),
        )

    def _resolve_bbox(
        self,
        *,
        block: DocumentBlock,
        image_width: int,
        image_height: int,
    ) -> BoundingBox:
        if block.coordinate_space == BlockCoordinateSpace.NORMALIZED:
            left = block.bounding_box.left * image_width
            top = block.bounding_box.top * image_height
            width = block.bounding_box.width * image_width
            height = block.bounding_box.height * image_height
            return BoundingBox(left=left, top=top, width=width, height=height)
        return BoundingBox(
            left=block.bounding_box.left,
            top=block.bounding_box.top,
            width=block.bounding_box.width,
            height=block.bounding_box.height,
        )
