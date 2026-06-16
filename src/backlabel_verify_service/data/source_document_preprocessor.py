from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from backlabel_verify_service.application.models import PreparedSourceDocument
from backlabel_verify_service.application.ports import SourceDocumentPreprocessError


class ResvgSourceDocumentPreprocessor:
    # 数据层负责 SVG 栅格化细节，application 层只拿规范化后的输入继续编排。
    provider_name = "resvg_py"

    def __init__(self, *, renderer: Callable[[str], bytes] | None = None) -> None:
        self._renderer = renderer or self._render_svg_to_png_bytes

    async def preprocess(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> PreparedSourceDocument:
        resolved_content_type = self._resolve_content_type(filename=filename, content_type=content_type)
        if not self._is_svg(filename=filename, content_type=resolved_content_type):
            return PreparedSourceDocument(
                filename=filename,
                content_type=resolved_content_type,
                file_bytes=file_bytes,
            )

        try:
            svg_string = file_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise SourceDocumentPreprocessError("SVG 文件不是有效的 UTF-8 文本") from error

        try:
            png_bytes = bytes(self._renderer(self._prepare_svg_for_render(svg_string)))
        except Exception as error:
            raise SourceDocumentPreprocessError(f"SVG 转 PNG 失败: {error}") from error

        return PreparedSourceDocument(
            filename=self._build_png_filename(filename),
            content_type="image/png",
            file_bytes=png_bytes,
            preprocessed=True,
            preprocessor_name=self.provider_name,
        )

    def _render_svg_to_png_bytes(self, svg_string: str) -> bytes:
        try:
            import resvg_py
        except ImportError as error:
            raise SourceDocumentPreprocessError(
                "resvg_py 依赖未安装，请先执行 uv sync"
            ) from error
        return bytes(resvg_py.svg_to_bytes(svg_string=svg_string))

    def _prepare_svg_for_render(self, svg_string: str) -> str:
        # 转曲 SVG 仍然保留矢量几何，直接高分辨率栅格化比“先出小图再放大”稳定很多。
        view_box_match = re.search(
            r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([-\d.]+)\s+([-\d.]+)\s*"',
            svg_string,
        )
        if view_box_match is None:
            return svg_string

        view_box_width = float(view_box_match.group(1))
        view_box_height = float(view_box_match.group(2))
        longest_side = max(view_box_width, view_box_height)
        if longest_side <= 0 or longest_side >= 4000:
            return svg_string

        scale = min(6.0, 4000.0 / longest_side)
        if scale <= 1.0:
            return svg_string

        target_width = max(1, round(view_box_width * scale))
        target_height = max(1, round(view_box_height * scale))
        return re.sub(
            r"<svg\b",
            f'<svg width="{target_width}" height="{target_height}"',
            svg_string,
            count=1,
        )

    def _resolve_content_type(self, *, filename: str, content_type: str | None) -> str:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        if normalized_content_type:
            return normalized_content_type
        if Path(filename).suffix.lower() == ".svg":
            return "image/svg+xml"
        return "application/octet-stream"

    def _is_svg(self, *, filename: str, content_type: str) -> bool:
        return content_type == "image/svg+xml" or Path(filename).suffix.lower() == ".svg"

    def _build_png_filename(self, filename: str) -> str:
        source_path = Path(filename)
        base_name = source_path.stem or source_path.name or "uploaded-file"
        return f"{base_name}.png"
