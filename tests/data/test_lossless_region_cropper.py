from __future__ import annotations

import io

from PIL import Image

from backlabel_verify_service.application.models import RegionCandidate
from backlabel_verify_service.data.lossless_region_cropper import (
    PillowLosslessRegionCropper,
)
from backlabel_verify_service.domain.models import BoundingBox


def _build_png_bytes(*, width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


async def test_lossless_region_cropper_supports_pixel_bbox() -> None:
    cropper = PillowLosslessRegionCropper()

    result = await cropper.crop(
        image_bytes=_build_png_bytes(width=200, height=100),
        image_mime_type="image/png",
        candidate=RegionCandidate(
            candidate_id="pixel-box",
            bounding_box=BoundingBox(left=20, top=10, width=60, height=30),
            score=0.9,
            rationale="像素坐标候选",
        ),
    )

    assert result.width == 60
    assert result.height == 30
    assert result.bounding_box == BoundingBox(left=20.0, top=10.0, width=60.0, height=30.0)


async def test_lossless_region_cropper_supports_normalized_bbox() -> None:
    cropper = PillowLosslessRegionCropper()

    result = await cropper.crop(
        image_bytes=_build_png_bytes(width=200, height=100),
        image_mime_type="image/png",
        candidate=RegionCandidate(
            candidate_id="normalized-box",
            bounding_box=BoundingBox(left=0.25, top=0.2, width=0.5, height=0.4),
            score=0.9,
            rationale="归一化坐标候选",
        ),
    )

    assert result.width == 100
    assert result.height == 40
    assert result.bounding_box == BoundingBox(left=50.0, top=20.0, width=100.0, height=40.0)
