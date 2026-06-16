from __future__ import annotations

import asyncio
import io
import json
import os
import zipfile
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx

from backlabel_verify_service.application.models import (
    BlockConfidence,
    BlockCoordinateSpace,
    BlockImageRef,
    BlockSource,
    BlockTextSpan,
    DocumentBlock,
    ParsedDocument,
    ParsedPage,
)
from backlabel_verify_service.application.ports import StructuredDocumentParseError
from backlabel_verify_service.domain.models import BoundingBox


@dataclass(slots=True, frozen=True)
class MineruBatchUploadResult:
    batch_id: str
    upload_url: str
    trace_id: str | None


@dataclass(slots=True, frozen=True)
class MineruTaskProgress:
    task_id: str
    state: str
    err_msg: str = ""
    full_zip_url: str | None = None
    trace_id: str | None = None


class PdfiumPageImageRenderer:
    # PDF 页图渲染独立成小边界，便于后续替换为别的 renderer。
    def __init__(self, *, scale: float = 2.0) -> None:
        self._scale = scale

    async def render(self, *, file_bytes: bytes) -> list[BlockImageRef]:
        return await asyncio.to_thread(self._render_sync, file_bytes)

    def _render_sync(self, file_bytes: bytes) -> list[BlockImageRef]:
        try:
            import pypdfium2 as pdfium
        except ImportError as error:
            raise StructuredDocumentParseError("pypdfium2 依赖未安装，无法渲染 PDF 页图") from error

        pages: list[BlockImageRef] = []
        document = pdfium.PdfDocument(file_bytes)
        try:
            for page_index in range(len(document)):
                page = document.get_page(page_index)
                bitmap = page.render(scale=self._scale)
                image = bitmap.to_pil()
                output = io.BytesIO()
                image.save(output, format="PNG")
                pages.append(
                    BlockImageRef(
                        page_number=page_index + 1,
                        image_bytes=output.getvalue(),
                        mime_type="image/png",
                        width=image.width,
                        height=image.height,
                    )
                )
                bitmap.close()
                page.close()
        except Exception as error:
            raise StructuredDocumentParseError(f"PDF 页图渲染失败: {error}") from error
        finally:
            document.close()
        return pages


class MineruApiClient:
    # 远端协议边界集中在这里，解析器只消费批量上传、轮询和 zip 下载结果。
    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        api_base: str,
        api_key: str,
        poll_interval_seconds: float = 2.0,
        timeout_seconds: float = 180.0,
        model_version: str = "vlm",
        language: str = "ch",
        enable_table: bool = True,
        enable_formula: bool = True,
        is_ocr: bool = True,
    ) -> None:
        self._http_client = http_client
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._poll_interval_seconds = poll_interval_seconds
        self._timeout_seconds = timeout_seconds
        self._model_version = model_version
        self._language = language
        self._enable_table = enable_table
        self._enable_formula = enable_formula
        self._is_ocr = is_ocr

    async def parse_file(
        self,
        *,
        filename: str,
        file_bytes: bytes,
    ) -> tuple[dict[str, object] | list[object], dict[str, object]]:
        batch_result = await self._apply_upload_url(filename=filename)
        await self._upload_file(upload_url=batch_result.upload_url, file_bytes=file_bytes)
        task_progress = await self._poll_batch_until_done(batch_id=batch_result.batch_id, filename=filename)
        zip_bytes = await self._download_zip(zip_url=task_progress.full_zip_url or "")
        payload = self._extract_content_list_payload(zip_bytes)
        summary = {
            "mineruBatchId": batch_result.batch_id,
            "mineruTaskId": task_progress.task_id or batch_result.batch_id,
            "mineruTraceId": task_progress.trace_id or batch_result.trace_id,
            "remoteState": task_progress.state,
            "zipSource": "remote_url",
        }
        return payload, summary

    async def _apply_upload_url(self, *, filename: str) -> MineruBatchUploadResult:
        response = await self._request(
            "POST",
            "/api/v4/file-urls/batch",
            json={
                "files": [
                    {
                        "name": filename,
                        "is_ocr": self._is_ocr,
                    }
                ],
                "model_version": self._model_version,
                "language": self._language,
                "enable_table": self._enable_table,
                "enable_formula": self._enable_formula,
            },
        )
        payload = self._load_json_response(response)
        data = self._require_dict(payload.get("data"), error_message="MinerU 上传地址响应缺少 data")
        batch_id = str(data.get("batch_id") or "").strip()
        file_urls = data.get("file_urls")
        upload_url = ""
        if isinstance(file_urls, list) and file_urls:
            upload_url = str(file_urls[0] or "").strip()
        if not batch_id or not upload_url:
            raise StructuredDocumentParseError("MinerU 上传地址响应缺少 batch_id 或 file_urls")
        return MineruBatchUploadResult(
            batch_id=batch_id,
            upload_url=upload_url,
            trace_id=str(payload.get("trace_id") or "").strip() or None,
        )

    async def _upload_file(self, *, upload_url: str, file_bytes: bytes) -> None:
        try:
            response = await self._get_client().put(upload_url, content=file_bytes)
        except httpx.HTTPError as error:
            raise StructuredDocumentParseError(f"MinerU 文件上传失败: {error}") from error
        if response.status_code >= 400:
            raise StructuredDocumentParseError(
                f"MinerU 文件上传失败: HTTP {response.status_code}"
            )

    async def _poll_batch_until_done(self, *, batch_id: str, filename: str) -> MineruTaskProgress:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout_seconds
        while True:
            if loop.time() > deadline:
                raise TimeoutError("MinerU 批量任务等待超时")
            response = await self._request("GET", f"/api/v4/extract-results/batch/{batch_id}")
            payload = self._load_json_response(response)
            data = self._require_dict(payload.get("data"), error_message="MinerU 批量结果响应缺少 data")
            extract_result = data.get("extract_result")
            items = extract_result if isinstance(extract_result, list) else []
            for item in items:
                if not isinstance(item, dict):
                    continue
                file_name = str(item.get("file_name") or "").strip()
                state = str(item.get("state") or "").strip().lower()
                if file_name and file_name != filename:
                    continue
                progress = MineruTaskProgress(
                    task_id=str(item.get("task_id") or batch_id),
                    state=state,
                    err_msg=str(item.get("err_msg") or "").strip(),
                    full_zip_url=str(item.get("full_zip_url") or "").strip() or None,
                    trace_id=str(payload.get("trace_id") or "").strip() or None,
                )
                if state == "done":
                    if not progress.full_zip_url:
                        raise StructuredDocumentParseError("MinerU 批量结果完成但缺少 full_zip_url")
                    return progress
                if state == "failed":
                    message = progress.err_msg or "unknown error"
                    raise StructuredDocumentParseError(f"MinerU 解析失败: {message}")
            await asyncio.sleep(self._poll_interval_seconds)

    async def _download_zip(self, *, zip_url: str) -> bytes:
        if not zip_url:
            raise StructuredDocumentParseError("MinerU 结果缺少 zip 下载地址")
        try:
            response = await self._get_client().get(zip_url)
        except httpx.HTTPError as error:
            raise StructuredDocumentParseError(f"MinerU 结果下载失败: {error}") from error
        if response.status_code >= 400:
            raise StructuredDocumentParseError(
                f"MinerU 结果下载失败: HTTP {response.status_code}"
            )
        return response.content

    def _extract_content_list_payload(self, zip_bytes: bytes) -> dict[str, object] | list[object]:
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
                matched_name = next(
                    (
                        name
                        for name in archive.namelist()
                        if name.endswith("content_list.json")
                    ),
                    None,
                )
                if matched_name is None:
                    raise StructuredDocumentParseError("MinerU 结果压缩包缺少 content_list.json")
                content = archive.read(matched_name).decode("utf-8")
        except zipfile.BadZipFile as error:
            raise StructuredDocumentParseError("MinerU 结果压缩包无效") from error
        return json.loads(content)

    async def _request(self, method: str, path: str, *, json: dict[str, object] | None = None) -> httpx.Response:
        client = self._get_client()
        try:
            response = await client.request(
                method,
                f"{self._api_base}{path}",
                headers=self._build_auth_headers(),
                json=json,
            )
        except httpx.HTTPError as error:
            raise StructuredDocumentParseError(f"MinerU API 请求失败: {error}") from error
        if response.status_code >= 400:
            raise StructuredDocumentParseError(f"MinerU API 请求失败: HTTP {response.status_code}")
        return response

    def _load_json_response(self, response: httpx.Response) -> dict[str, object]:
        try:
            payload = response.json()
        except ValueError as error:
            raise StructuredDocumentParseError("MinerU API 响应不是合法 JSON") from error
        if not isinstance(payload, dict):
            raise StructuredDocumentParseError("MinerU API 响应结构非法")
        code = payload.get("code")
        if code not in (0, "0", None):
            message = str(payload.get("msg") or "unknown error")
            raise StructuredDocumentParseError(f"MinerU API 返回错误: {message}")
        return payload

    def _build_auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "*/*",
        }

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is not None:
            return self._http_client
        self._http_client = httpx.AsyncClient(timeout=self._timeout_seconds)
        return self._http_client

    def _require_dict(self, payload: object, *, error_message: str) -> dict[str, object]:
        if not isinstance(payload, dict):
            raise StructuredDocumentParseError(error_message)
        return payload


class MineruStructuredDocumentParser:
    # 解析器只输出统一块模型，不把 MinerU 的原始字段形状泄漏到上层。
    parser_name = "mineru-api-vlm"

    def __init__(
        self,
        *,
        payload_loader: Callable[..., Awaitable[dict[str, object] | list[object]]] | None = None,
        page_image_renderer: PdfiumPageImageRenderer | None = None,
        http_client: httpx.AsyncClient | None = None,
        poll_interval_seconds: float = 2.0,
        timeout_seconds: float = 180.0,
        model_version: str = "vlm",
        language: str = "ch",
        enable_table: bool = True,
        enable_formula: bool = True,
        is_ocr: bool = True,
        api_base: str | None = None,
    ) -> None:
        self._payload_loader = payload_loader
        self._page_image_renderer = page_image_renderer or PdfiumPageImageRenderer()
        self._http_client = http_client
        self._poll_interval_seconds = poll_interval_seconds
        self._timeout_seconds = timeout_seconds
        self._model_version = model_version
        self._language = language
        self._enable_table = enable_table
        self._enable_formula = enable_formula
        self._is_ocr = is_ocr
        self._api_base = api_base

    async def parse(
        self,
        *,
        filename: str,
        content_type: str | None,
        file_bytes: bytes,
    ) -> ParsedDocument:
        if not self._is_pdf(filename=filename, content_type=content_type):
            raise StructuredDocumentParseError("MinerU 解析器当前只支持 PDF 输入")

        payload, remote_summary = await self._load_payload(
            filename=filename,
            file_bytes=file_bytes,
        )
        page_images = await self._page_image_renderer.render(file_bytes=file_bytes)
        pages = [
            ParsedPage(
                page_number=image_ref.page_number,
                width=image_ref.width,
                height=image_ref.height,
                image_ref=image_ref,
            )
            for image_ref in page_images
        ]
        content_list = self._extract_content_list(payload)
        blocks = [
            block
            for index, item in enumerate(content_list)
            if (block := self._map_block(index=index, payload=item)) is not None
        ]
        return ParsedDocument(
            filename=filename,
            content_type=(content_type or "application/pdf").split(";", 1)[0].strip().lower() or "application/pdf",
            parser_name=self.parser_name,
            pages=pages,
            blocks=blocks,
            raw_summary={
                "blockCount": len(blocks),
                "pageCount": len(pages),
                **remote_summary,
            },
        )

    async def _load_payload(
        self,
        *,
        filename: str,
        file_bytes: bytes,
    ) -> tuple[dict[str, object] | list[object], dict[str, object]]:
        if self._payload_loader is not None:
            payload_result = self._payload_loader(filename=filename, file_bytes=file_bytes)
            payload = await payload_result if asyncio.iscoroutine(payload_result) else payload_result
            return payload, {}
        api_key = self._resolve_api_key()
        client = MineruApiClient(
            http_client=self._http_client,
            api_base=self._resolve_api_base(),
            api_key=api_key,
            poll_interval_seconds=self._poll_interval_seconds,
            timeout_seconds=self._timeout_seconds,
            model_version=self._model_version,
            language=self._language,
            enable_table=self._enable_table,
            enable_formula=self._enable_formula,
            is_ocr=self._is_ocr,
        )
        return await client.parse_file(filename=filename, file_bytes=file_bytes)

    def _build_auth_headers(self) -> dict[str, str]:
        api_key = self._resolve_api_key()
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "*/*",
        }

    def _resolve_api_key(self) -> str:
        api_key = os.getenv("MINERU_API_KEY", "").strip()
        if not api_key:
            raise StructuredDocumentParseError("未配置 MINERU_API_KEY，无法调用 MinerU 官方 API")
        return api_key

    def _resolve_api_base(self) -> str:
        configured = self._api_base.strip() if self._api_base is not None else ""
        env_base = os.getenv("MINERU_API_BASE", "").strip()
        return configured or env_base or "https://mineru.net"

    def _extract_content_list(self, payload: dict[str, object] | list[object]) -> list[dict[str, object]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            direct = payload.get("content_list")
            if isinstance(direct, list):
                return [item for item in direct if isinstance(item, dict)]
            data_payload = payload.get("data")
            if isinstance(data_payload, dict):
                nested = data_payload.get("content_list")
                if isinstance(nested, list):
                    return [item for item in nested if isinstance(item, dict)]
        raise StructuredDocumentParseError("MinerU 输出里找不到 content_list")

    def _map_block(
        self,
        *,
        index: int,
        payload: dict[str, object],
    ) -> DocumentBlock | None:
        text = str(payload.get("text") or payload.get("content") or "").strip()
        bbox = self._extract_bbox(payload.get("bbox") or payload.get("box"))
        if bbox is None:
            return None
        spans: list[BlockTextSpan] = []
        raw_spans = payload.get("spans")
        if isinstance(raw_spans, list):
            for item in raw_spans:
                if not isinstance(item, dict):
                    continue
                span_bbox = self._extract_bbox(item.get("bbox"))
                spans.append(
                    BlockTextSpan(
                        text=str(item.get("text") or "").strip(),
                        bounding_box=span_bbox,
                    )
                )
        score = payload.get("score", payload.get("confidence"))
        confidence = None
        if isinstance(score, (int, float)):
            confidence = BlockConfidence(text=float(score))
        return DocumentBlock(
            block_id=str(payload.get("id") or payload.get("block_id") or f"mineru_block_{index}"),
            page_number=int(payload.get("page_idx", payload.get("page_no", 0))) + 1,
            bounding_box=bbox,
            block_type=str(payload.get("type") or payload.get("category") or "text"),
            text=text,
            reading_order=int(payload.get("reading_order", payload.get("order", index))),
            source=BlockSource.MINERU,
            coordinate_space=BlockCoordinateSpace.PIXEL,
            confidence=confidence,
            spans=spans,
        )

    def _extract_bbox(self, payload: object) -> BoundingBox | None:
        if isinstance(payload, list) and len(payload) >= 4:
            try:
                left = float(payload[0])
                top = float(payload[1])
                right = float(payload[2])
                bottom = float(payload[3])
                return BoundingBox(
                    left=left,
                    top=top,
                    width=max(0.0, right - left),
                    height=max(0.0, bottom - top),
                )
            except (TypeError, ValueError):
                return None
        if isinstance(payload, dict):
            try:
                if {"left", "top", "width", "height"}.issubset(payload):
                    return BoundingBox(
                        left=float(payload["left"]),
                        top=float(payload["top"]),
                        width=float(payload["width"]),
                        height=float(payload["height"]),
                    )
                if {"x", "y", "width", "height"}.issubset(payload):
                    return BoundingBox(
                        left=float(payload["x"]),
                        top=float(payload["y"]),
                        width=float(payload["width"]),
                        height=float(payload["height"]),
                    )
            except (TypeError, ValueError):
                return None
        return None

    def _is_pdf(self, *, filename: str, content_type: str | None) -> bool:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        return normalized_content_type == "application/pdf" or filename.lower().endswith(".pdf")
