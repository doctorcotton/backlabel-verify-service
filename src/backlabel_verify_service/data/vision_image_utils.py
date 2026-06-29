from __future__ import annotations

import io

from PIL import Image


def build_preview_image(
    *,
    image_bytes: bytes,
    image_mime_type: str,
    max_side: float,
) -> tuple[bytes, str]:
    if max_side <= 0:
        return image_bytes, image_mime_type
    image = Image.open(io.BytesIO(image_bytes))
    longest_side = max(image.width, image.height)
    if longest_side <= max_side:
        return image_bytes, image_mime_type
    scale = max_side / float(longest_side)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    output = io.BytesIO()
    resized.save(output, format="PNG")
    return output.getvalue(), "image/png"
