from __future__ import annotations

import io

from PIL import Image

from backlabel_verify_service.application.models import (
    BlockCoordinateSpace,
    BlockImageRef,
    BlockSource,
    DocumentBlock,
)
from backlabel_verify_service.data.block_cropper import PillowBlockCropper
from backlabel_verify_service.domain.models import BoundingBox


def _build_page_image() -> BlockImageRef:
    image = Image.new("RGB", (100, 80), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return BlockImageRef(
        page_number=1,
        image_bytes=buffer.getvalue(),
        mime_type="image/png",
        width=100,
        height=80,
    )


async def test_block_cropper_crops_pixel_bbox_and_restores_offsets() -> None:
    cropper = PillowBlockCropper()
    cropped = await cropper.crop(
        page_image=_build_page_image(),
        block=DocumentBlock(
            block_id="block_pixel",
            page_number=1,
            bounding_box=BoundingBox(left=10, top=20, width=30, height=15),
            block_type="text",
            text="配料",
            reading_order=1,
            source=BlockSource.MINERU,
            coordinate_space=BlockCoordinateSpace.PIXEL,
        ),
    )

    image = Image.open(io.BytesIO(cropped.image_bytes))
    assert cropped.offset_x <= 10
    assert cropped.offset_y <= 20
    assert cropped.scale >= 1.0
    assert image.width >= 30
    assert image.height >= 15


async def test_block_cropper_supports_normalized_bbox_and_clamps_overflow() -> None:
    cropper = PillowBlockCropper(upscale_factor=1)
    cropped = await cropper.crop(
        page_image=_build_page_image(),
        block=DocumentBlock(
            block_id="block_normalized",
            page_number=1,
            bounding_box=BoundingBox(left=0.8, top=0.75, width=0.4, height=0.4),
            block_type="text",
            text="贮存条件",
            reading_order=2,
            source=BlockSource.MINERU,
            coordinate_space=BlockCoordinateSpace.NORMALIZED,
        ),
    )

    image = Image.open(io.BytesIO(cropped.image_bytes))
    assert cropped.offset_x >= 0
    assert cropped.offset_y >= 0
    assert image.width > 0
    assert image.height > 0
    assert cropped.offset_x + cropped.original_width <= 100
    assert cropped.offset_y + cropped.original_height <= 80
