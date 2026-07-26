from __future__ import annotations

import io
import zipfile

import httpx

from backlabel_verify_service.application.models import (
    BlockCoordinateSpace,
    BlockImageRef,
    BlockSource,
)
from backlabel_verify_service.application.ports import StructuredDocumentParseError
from backlabel_verify_service.data.mineru_structured_document_parser import (
    MineruStructuredDocumentParser,
)


class StubPageImageRenderer:
    async def render(self, *, file_bytes: bytes) -> list[BlockImageRef]:
        assert file_bytes == b"%PDF-1.7 fake"
        return [
            BlockImageRef(
                page_number=1,
                image_bytes=b"page-1-image",
                mime_type="image/png",
                width=800,
                height=1000,
            )
        ]


async def _load_payload(*, filename: str, file_bytes: bytes) -> dict[str, object]:
    assert filename == "sample.pdf"
    assert file_bytes == b"%PDF-1.7 fake"
    return {
        "content_list": [
            {
                "id": "block_ingredients",
                "page_idx": 0,
                "type": "text",
                "text": "配料：水、白砂糖",
                "score": 0.97,
                "reading_order": 3,
                "bbox": [12, 24, 180, 60],
                "spans": [
                    {
                        "text": "配料：水、白砂糖",
                        "bbox": [12, 24, 180, 60],
                    }
                ],
            }
        ]
    }


async def test_mineru_parser_maps_payload_to_structured_document() -> None:
    parser = MineruStructuredDocumentParser(
        payload_loader=_load_payload,
        page_image_renderer=StubPageImageRenderer(),
    )

    parsed = await parser.parse(
        filename="sample.pdf",
        content_type="application/pdf",
        file_bytes=b"%PDF-1.7 fake",
    )

    assert parsed.parser_name == "mineru-api-vlm"
    assert parsed.content_type == "application/pdf"
    assert parsed.raw_summary == {
        "blockCount": 1,
        "pageCount": 1,
    }
    assert len(parsed.pages) == 1
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[0].image_ref.width == 800
    assert len(parsed.blocks) == 1
    block = parsed.blocks[0]
    assert block.block_id == "block_ingredients"
    assert block.page_number == 1
    assert block.block_type == "text"
    assert block.text == "配料：水、白砂糖"
    assert block.confidence.text == 0.97
    assert block.reading_order == 3
    assert block.source == BlockSource.MINERU
    assert block.coordinate_space == BlockCoordinateSpace.PIXEL
    assert block.bounding_box.left == 12
    assert block.bounding_box.width == 168
    assert block.spans[0].text == "配料：水、白砂糖"


async def test_mineru_parser_uses_official_api_upload_poll_and_zip_download(monkeypatch) -> None:
    monkeypatch.setenv("MINERU_API_KEY", "mineru-token")
    requests: list[tuple[str, str]] = []
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w") as archive:
        archive.writestr(
            "sample_content_list.json",
            '{"content_list":[{"id":"block_from_api","page_idx":0,"type":"text","text":"净含量 500ml","score":0.96,"bbox":[10,20,120,48]}]}',
        )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, str(request.url)))
        if request.method == "POST" and request.url.path == "/api/v4/file-urls/batch":
            assert request.headers["authorization"] == "Bearer mineru-token"
            assert request.headers["content-type"].startswith("application/json")
            payload = request.read().decode("utf-8")
            assert '"model_version":"vlm"' in payload
            assert '"language":"ch"' in payload
            assert '"is_ocr":true' in payload
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "trace_id": "trace_apply",
                    "data": {
                        "batch_id": "batch_123",
                        "file_urls": ["https://upload.example.com/file-1"],
                    },
                },
            )
        if request.method == "PUT" and str(request.url) == "https://upload.example.com/file-1":
            assert request.read() == b"%PDF-1.7 fake"
            return httpx.Response(200, text="")
        if request.method == "GET" and request.url.path == "/api/v4/extract-results/batch/batch_123":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "msg": "ok",
                    "trace_id": "trace_batch",
                    "data": {
                        "batch_id": "batch_123",
                        "extract_result": [
                            {
                                "file_name": "sample.pdf",
                                "task_id": "task_123",
                                "state": "done",
                                "full_zip_url": "https://download.example.com/result.zip",
                                "err_msg": "",
                            }
                        ],
                    },
                },
            )
        if request.method == "GET" and str(request.url) == "https://download.example.com/result.zip":
            return httpx.Response(
                200,
                content=zip_buffer.getvalue(),
                headers={"content-type": "application/zip"},
            )
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    parser = MineruStructuredDocumentParser(
        page_image_renderer=StubPageImageRenderer(),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    parsed = await parser.parse(
        filename="sample.pdf",
        content_type="application/pdf",
        file_bytes=b"%PDF-1.7 fake",
    )

    assert parsed.parser_name == "mineru-api-vlm"
    assert parsed.raw_summary["mineruTaskId"] == "task_123"
    assert parsed.raw_summary["mineruTraceId"] == "trace_batch"
    assert parsed.raw_summary["remoteState"] == "done"
    assert parsed.raw_summary["zipSource"] == "remote_url"
    assert parsed.blocks[0].text == "净含量 500ml"
    assert requests == [
        ("POST", "https://mineru.net/api/v4/file-urls/batch"),
        ("PUT", "https://upload.example.com/file-1"),
        ("GET", "https://mineru.net/api/v4/extract-results/batch/batch_123"),
        ("GET", "https://download.example.com/result.zip"),
    ]


async def test_mineru_parser_preserves_empty_text_block_for_fallback() -> None:
    async def load_payload(*, filename: str, file_bytes: bytes) -> dict[str, object]:
        assert filename == "sample.pdf"
        assert file_bytes == b"%PDF-1.7 fake"
        return {
            "content_list": [
                {
                    "id": "table_block",
                    "page_idx": 0,
                    "type": "table",
                    "text": "",
                    "score": 0.41,
                    "bbox": [20, 40, 280, 180],
                }
            ]
        }

    parser = MineruStructuredDocumentParser(
        payload_loader=load_payload,
        page_image_renderer=StubPageImageRenderer(),
    )

    parsed = await parser.parse(
        filename="sample.pdf",
        content_type="application/pdf",
        file_bytes=b"%PDF-1.7 fake",
    )

    assert len(parsed.blocks) == 1
    assert parsed.blocks[0].block_id == "table_block"
    assert parsed.blocks[0].text == ""
    assert parsed.blocks[0].block_type == "table"


async def test_mineru_parser_requires_api_key_for_default_remote_mode(monkeypatch) -> None:
    monkeypatch.delenv("MINERU_API_KEY", raising=False)
    parser = MineruStructuredDocumentParser(page_image_renderer=StubPageImageRenderer())

    try:
        await parser.parse(
            filename="sample.pdf",
            content_type="application/pdf",
            file_bytes=b"%PDF-1.7 fake",
        )
    except StructuredDocumentParseError as error:
        assert "MINERU_API_KEY" in str(error)
    else:
        raise AssertionError("expected StructuredDocumentParseError")


def test_mineru_parser_passes_api_key_to_request_headers(monkeypatch) -> None:
    monkeypatch.setenv("MINERU_API_KEY", "mineru-token")
    parser = MineruStructuredDocumentParser()

    headers = parser._build_auth_headers()

    assert headers["Authorization"] == "Bearer mineru-token"


def test_mineru_parser_resolves_api_base_when_base_is_configured(monkeypatch) -> None:
    monkeypatch.setenv("MINERU_API_BASE", "https://mineru.net")
    parser = MineruStructuredDocumentParser()

    assert parser._resolve_api_base() == "https://mineru.net"
