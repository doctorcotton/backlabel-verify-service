import asyncio
import json

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.application.models import BlockConfidence, BlockCoordinateSpace, BlockImageRef, BlockSource, CroppedBlockImage, DocumentBlock, ParsedDocument, ParsedPage
from backlabel_verify_service.data.mineru_structured_document_parser import MineruStructuredDocumentParser
from backlabel_verify_service.presentation.api import create_app
from backlabel_verify_service.domain.models import BoundingBox, OcrProviderResult, RecognizedTextLine
from tests.support import build_test_service

SVG_SAMPLE_BYTES = b'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16" fill="#ffffff"/></svg>'
PDF_SAMPLE_BYTES = b"%PDF-1.7 fake"


class StubPdfStructuredDocumentParser:
    async def parse(self, *, filename: str, content_type: str | None, file_bytes: bytes) -> ParsedDocument:
        assert filename == "label.pdf"
        assert file_bytes == PDF_SAMPLE_BYTES
        return ParsedDocument(
            filename=filename,
            content_type=content_type or "application/pdf",
            parser_name="mineru-cli",
            pages=[
                ParsedPage(
                    page_number=1,
                    width=640,
                    height=480,
                    image_ref=BlockImageRef(
                        page_number=1,
                        image_bytes=b"page-image",
                        mime_type="image/png",
                        width=640,
                        height=480,
                    ),
                )
            ],
            blocks=[
                DocumentBlock(
                    block_id="block_ingredients",
                    page_number=1,
                    bounding_box=BoundingBox(left=120, top=220, width=160, height=40),
                    block_type="text",
                    text="饮用水，白砂唐",
                    reading_order=1,
                    source=BlockSource.MINERU,
                    coordinate_space=BlockCoordinateSpace.PIXEL,
                    confidence=BlockConfidence(text=0.2),
                )
            ],
            raw_summary={"blockCount": 1, "pageCount": 1},
        )


class StubPdfCropper:
    provider_name = "stub-pdf-cropper"

    async def crop(self, *, page_image: BlockImageRef, block: DocumentBlock) -> CroppedBlockImage:
        assert page_image.page_number == 1
        assert block.block_id == "block_ingredients"
        return CroppedBlockImage(
            block_id=block.block_id,
            page_number=1,
            image_bytes=b"cropped-image",
            mime_type="image/png",
            offset_x=120,
            offset_y=220,
            scale=1.0,
            original_width=160,
            original_height=40,
        )


class StubPdfOcrProvider:
    provider_name = "stub-pdf-ocr"
    model_profile = "stub-pdf"

    async def recognize(self, context) -> OcrProviderResult:
        assert context.file_bytes == b"cropped-image"
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="饮用水，白砂糖",
                    confidence=0.99,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=0, top=0, width=90, height=20),
                    polygon=((0, 0), (90, 0), (90, 20), (0, 20)),
                )
            ],
            artifact_json='{"rec_texts":["饮用水，白砂糖"],"rec_scores":[0.99]}',
            summary={"lineCount": 1, "avgConfidence": 0.99},
        )


class StubPdfPageImageRenderer:
    async def render(self, *, file_bytes: bytes) -> list[BlockImageRef]:
        assert file_bytes == PDF_SAMPLE_BYTES
        return [
            BlockImageRef(
                page_number=1,
                image_bytes=b"page-image",
                mime_type="image/png",
                width=640,
                height=480,
            )
        ]


async def test_verify_flow_returns_async_task_and_queryable_result() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verify",
            data={
                "documentId": "doc-pass",
                "pipelineProfile": "ocr_then_llm",
                "debug": "true",
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )

        assert response.status_code == 202
        payload = response.json()
        task_id = payload["taskId"]
        assert response.headers["x-trace-id"] == payload["traceId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        assert task_response.status_code == 200
        payload = task_response.json()
        assert task_response.headers["x-trace-id"] == payload["traceId"]
        assert payload["status"] == "SUCCEEDED"
        assert payload["startedAt"] is not None
        assert payload["report"]["status"] == "PASS"
        assert payload["report"]["pipelineProfile"] == "ocr_then_llm"
        assert payload["report"]["items"][0]["ocrRawText"] == "饮用水，白砂唐"
        assert payload["report"]["items"][0]["llmCorrectedText"] == "饮用水，白砂糖"
        assert payload["report"]["items"][0]["matchedRule"] == "exact_match"
        assert payload["report"]["items"][0]["decisionReason"] == "exact_text_matched"
        assert payload["report"]["items"][0]["evidence"]["sourceStage"] == "post_process"

        artifacts_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts")
        assert artifacts_response.status_code == 200
        assert artifacts_response.headers["x-trace-id"] == payload["traceId"]
        stage_names = [item["stageName"] for item in artifacts_response.json()["items"]]
        assert "source_file" in stage_names
        assert "canonical_extraction" in stage_names
        assert "verification_report" in stage_names

        metrics_response = await client.get("/metrics")
        assert metrics_response.status_code == 200
        assert metrics_response.headers["content-type"].startswith("text/plain")
        assert 'backlabel_verify_tasks_total{pipeline_profile="ocr_then_llm",status="succeeded"} 1.0' in metrics_response.text
        assert 'backlabel_verify_provider_duration_ms_count{pipeline_profile="ocr_then_llm",provider_name="mock-llm",stage_name="post_process",status="succeeded"} 1.0' in metrics_response.text
        assert 'backlabel_verify_task_queue_total{pipeline_profile="ocr_then_llm",status="queued"} 1.0' in metrics_response.text


async def test_pipelines_endpoint_and_benchmark_endpoint_return_supported_profiles(monkeypatch) -> None:
    # 这条断言只校验默认能力面，先屏蔽本机额外 provider 环境变量避免结果漂移。
    monkeypatch.delenv("AGENT_OCR_PROVIDER_SPECS", raising=False)
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        pipelines_response = await client.get("/api/v1/pipelines")
        assert pipelines_response.status_code == 200
        assert pipelines_response.json()["items"] == [
            {"pipelineProfile": "ocr_only", "providers": ["mock-rasterizer", "mock-roi", "paddleocr-ppocrv5-server"]},
            {"pipelineProfile": "vlm_only", "providers": ["mock-rasterizer", "mock-roi", "mock-vlm"]},
            {"pipelineProfile": "ocr_then_llm", "providers": ["mock-rasterizer", "mock-roi", "paddleocr-ppocrv5-server", "mock-llm"]},
            {"pipelineProfile": "agent_block_vlm", "providers": ["vllm_a", "vllm_b"]},
        ]

        benchmark_response = await client.post(
            "/api/v1/benchmarks/verify",
            data={
                "documentId": "doc-low-confidence",
                "pipelineProfiles": ["ocr_only", "vlm_only"],
                "debug": "true",
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )
        assert benchmark_response.status_code == 200
        payload = benchmark_response.json()
        assert [item["pipelineProfile"] for item in payload["items"]] == ["ocr_only", "vlm_only"]
        assert payload["items"][0]["report"]["status"] == "FAIL"
        assert payload["items"][1]["report"]["status"] == "REVIEW"
        assert payload["items"][1]["report"]["items"][0]["decisionReason"] == "text_mismatch_but_low_confidence"


async def test_verify_endpoint_accepts_svg_upload_and_persists_png_artifact() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verify",
            data={
                "documentId": "doc-pass",
                "pipelineProfile": "ocr_only",
                "debug": "true",
            },
            files={"file": ("label.svg", SVG_SAMPLE_BYTES, "image/svg+xml")},
        )

        assert response.status_code == 202
        task_id = response.json()["taskId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        artifacts_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts")
        items = artifacts_response.json()["items"]
        stage_names = [item["stageName"] for item in items]
        assert "source_file" in stage_names
        assert "svg_to_png" in stage_names
        assert any(item["stageName"] == "source_file" and item["contentType"] == "image/svg+xml" for item in items)
        assert any(item["stageName"] == "svg_to_png" and item["contentType"] == "image/png" for item in items)


async def test_benchmark_endpoint_accepts_svg_upload_for_all_profiles() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/benchmarks/verify",
            data={
                "documentId": "doc-low-confidence",
                "pipelineProfiles": ["ocr_only", "vlm_only"],
                "debug": "true",
            },
            files={"file": ("label.svg", SVG_SAMPLE_BYTES, "image/svg+xml")},
        )

        assert response.status_code == 200
        payload = response.json()
        assert [item["pipelineProfile"] for item in payload["items"]] == ["ocr_only", "vlm_only"]
        for item in payload["items"]:
            stage_names = [artifact["stageName"] for artifact in item["report"]["artifacts"]]
            assert "source_file" in stage_names
            assert "svg_to_png" in stage_names


async def test_verify_endpoint_accepts_pdf_upload_and_exposes_document_parse_artifacts() -> None:
    transport = ASGITransport(
        app=create_app(
            service=build_test_service(
                ocr_provider=StubPdfOcrProvider(),
                structured_document_parser=StubPdfStructuredDocumentParser(),
                block_cropper=StubPdfCropper(),
            )
        )
    )
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verify",
            data={
                "documentId": "doc-pass",
                "pipelineProfile": "ocr_only",
                "debug": "true",
            },
            files={"file": ("label.pdf", PDF_SAMPLE_BYTES, "application/pdf")},
        )

        assert response.status_code == 202
        task_id = response.json()["taskId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        assert task_response.json()["status"] == "SUCCEEDED"

        artifacts_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts")
        assert artifacts_response.status_code == 200
        stage_names = [item["stageName"] for item in artifacts_response.json()["items"]]
        assert "source_file" in stage_names
        assert "document_parse" in stage_names
        assert "block_plan" in stage_names
        assert "block_crop" in stage_names


async def test_verify_endpoint_returns_clear_error_when_mineru_api_key_missing(monkeypatch) -> None:
    monkeypatch.delenv("MINERU_API_KEY", raising=False)
    transport = ASGITransport(
        app=create_app(
            service=build_test_service(
                structured_document_parser=MineruStructuredDocumentParser(
                    page_image_renderer=StubPdfPageImageRenderer(),
                )
            )
        )
    )
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verify",
            data={
                "documentId": "doc-pass",
                "pipelineProfile": "ocr_only",
                "debug": "true",
            },
            files={"file": ("label.pdf", PDF_SAMPLE_BYTES, "application/pdf")},
        )

        assert response.status_code == 202
        task_id = response.json()["taskId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "FAILED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        payload = task_response.json()
        assert payload["status"] == "FAILED"
        assert payload["error"]["code"] == "STRUCTURED_DOCUMENT_PARSE_FAILED"
        assert "MINERU_API_KEY" in payload["error"]["message"]


async def test_transcriptions_endpoint_returns_task_with_transcription_payload() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/transcriptions",
            data={
                "documentId": "doc-pass",
                "debug": "true",
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )

        assert response.status_code == 202
        task_id = response.json()["taskId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        payload = task_response.json()
        assert payload["taskKind"] == "TRANSCRIPTION"
        assert payload["transcription"]["fullText"] == "饮用水，白砂唐"
        assert payload["transcription"]["blocks"][0]["text"] == "饮用水，白砂唐"
        assert payload["verification"] is None


async def test_verifications_endpoint_accepts_inline_expected_fields_json() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verifications",
            data={
                "documentId": "doc-pass",
                "debug": "true",
                "expectedFields": json.dumps(
                    [
                        {
                            "fieldKey": "ingredients",
                            "expectedText": "饮用水，白砂糖",
                            "comparisonRule": "exact_match",
                            "required": True,
                            "reviewConfidenceThreshold": 0.6,
                        }
                    ],
                    ensure_ascii=False,
                ),
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )

        assert response.status_code == 202
        task_id = response.json()["taskId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        payload = task_response.json()
        assert payload["taskKind"] == "VERIFICATION"
        assert payload["transcription"]["fullText"] == "饮用水，白砂唐"
        assert payload["verification"]["summary"]["checkedFieldCount"] == 1
        assert payload["verification"]["items"][0]["actualText"] == "饮用水，白砂糖"
        assert payload["verification"]["items"][0]["status"] == "PASS"
