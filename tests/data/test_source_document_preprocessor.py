from backlabel_verify_service.application.ports import SourceDocumentPreprocessError
from backlabel_verify_service.data.source_document_preprocessor import (
    ResvgSourceDocumentPreprocessor,
)

SVG_SAMPLE_BYTES = b'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12"><rect width="12" height="12" fill="#ffffff"/></svg>'


async def test_resvg_source_document_preprocessor_passthrough_for_non_svg() -> None:
    preprocessor = ResvgSourceDocumentPreprocessor()

    result = await preprocessor.preprocess(
        filename="label.png",
        content_type="image/png",
        file_bytes=b"png-bytes",
    )

    assert result.preprocessed is False
    assert result.filename == "label.png"
    assert result.content_type == "image/png"
    assert result.file_bytes == b"png-bytes"


async def test_resvg_source_document_preprocessor_renders_svg_to_png() -> None:
    preprocessor = ResvgSourceDocumentPreprocessor()

    result = await preprocessor.preprocess(
        filename="label.svg",
        content_type="image/svg+xml",
        file_bytes=SVG_SAMPLE_BYTES,
    )

    assert result.preprocessed is True
    assert result.preprocessor_name == "resvg_py"
    assert result.filename == "label.png"
    assert result.content_type == "image/png"
    assert result.file_bytes.startswith(b"\x89PNG\r\n\x1a\n")


async def test_resvg_source_document_preprocessor_raises_for_invalid_svg() -> None:
    preprocessor = ResvgSourceDocumentPreprocessor()

    try:
        await preprocessor.preprocess(
            filename="broken.svg",
            content_type="image/svg+xml",
            file_bytes=b"<svg",
        )
    except SourceDocumentPreprocessError as error:
        assert "SVG 转 PNG 失败" in str(error)
    else:
        raise AssertionError("expected SourceDocumentPreprocessError")


async def test_resvg_source_document_preprocessor_scales_viewbox_svg_for_higher_resolution() -> None:
    svg_bytes = (
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 40">'
        b'<rect width="100" height="40" fill="#ffffff"/></svg>'
    )
    preprocessor = ResvgSourceDocumentPreprocessor()

    result = await preprocessor.preprocess(
        filename="label.svg",
        content_type="image/svg+xml",
        file_bytes=svg_bytes,
    )

    # PNG IHDR 固定落在 16-24 字节，这里直接按大端读取宽高，避免为测试再引入额外依赖。
    width = int.from_bytes(result.file_bytes[16:20], byteorder="big")
    height = int.from_bytes(result.file_bytes[20:24], byteorder="big")

    assert width == 600
    assert height == 240
