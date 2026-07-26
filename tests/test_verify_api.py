import asyncio
import json

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.presentation.api import create_app
from tests.support import (
    RecordingExpectedFieldProvider,
    StubFieldWorkflowRuntime,
    build_test_service,
)

PDF_SAMPLE_BYTES = b"%PDF-1.7 fake"


async def test_verify_endpoint_returns_gone_and_points_to_formal_verifications() -> None:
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

    assert response.status_code == 410
    assert response.json()["detail"] == "旧 verify 入口 已下线，请改用 /api/v1/verifications"


async def test_pipelines_endpoint_only_returns_agent_block_vlm(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_ACTIVE_PROFILE", "legacy")
    monkeypatch.setenv(
        "AGENT_OCR_PROVIDER_SPECS",
        '[{"name":"vllm_a","baseUrl":"http://127.0.0.1:8787/v1","apiKey":"local-key","model":"mock-a","apiMode":"chat_completions"},{"name":"vllm_b","baseUrl":"http://127.0.0.1:8788/v1","apiKey":"local-key","model":"mock-b","apiMode":"chat_completions"}]',
    )
    monkeypatch.setenv("KIMI_API_KEY", "")
    monkeypatch.setenv("QWEN_API_KEY", "")
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        pipelines_response = await client.get("/api/v1/pipelines")
        assert pipelines_response.status_code == 200
        providers = pipelines_response.json()["items"][0]["providers"]
        assert [item["name"] for item in providers] == ["vllm_a", "vllm_b"]
        assert [item["tier"] for item in providers] == ["primary", "secondary"]
        assert all("baseUrl" not in item and "apiKey" not in item for item in providers)


async def test_benchmark_verify_endpoint_returns_field_level_pipeline_comparison_and_supports_template_id() -> None:
    expected_field_provider = RecordingExpectedFieldProvider()
    transport = ASGITransport(
        app=create_app(
            service=build_test_service(
                expected_field_provider=expected_field_provider,
                field_workflow_runtime=StubFieldWorkflowRuntime(),
                enable_agent_field_runtime=True,
            )
        )
    )
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/benchmarks/verify",
            data={
                "documentId": "doc-template",
                "templateId": "template-001",
                "pipelineProfiles": ["agent_vlm_only", "agent_block_vlm"],
                "debug": "true",
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert expected_field_provider.calls == [("doc-template", "template-001")]
    assert payload["documentId"] == "doc-template"
    assert payload["templateId"] == "template-001"
    assert [item["pipelineProfile"] for item in payload["pipelineResults"]] == [
        "agent_vlm_only",
        "agent_block_vlm",
    ]
    assert payload["fieldComparisons"] == [
        {
            "fieldKey": "ingredients",
            "expectedText": "饮用水，白砂糖",
            "pipelines": [
                {
                    "pipelineProfile": "agent_vlm_only",
                    "status": "PASS",
                    "decisionReason": "exact_text_matched",
                    "matchedRule": "verbatim_match",
                    "actualText": "饮用水，白砂糖",
                    "recognizedText": "饮用水，白砂糖",
                },
                    {
                        "pipelineProfile": "agent_block_vlm",
                        "status": "REVIEW",
                        "decisionReason": "layout_evidence_missing",
                    "matchedRule": "verbatim_match",
                    "actualText": "饮用水，白砂糖",
                    "recognizedText": "饮用水，白砂糖",
                },
            ],
        }
    ]


async def test_transcriptions_endpoint_returns_gone_and_points_to_formal_verifications() -> None:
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

    assert response.status_code == 410
    assert response.json()["detail"] == "旧转写入口 已下线，请改用 /api/v1/verifications"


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
        assert payload["pipelineProfile"] == "agent_block_vlm"
        assert payload["transcription"]["fullText"] == "饮用水，白砂糖"
        assert payload["verification"]["summary"]["checkedFieldCount"] == 1
        assert payload["verification"]["items"][0]["actualText"] == "饮用水，白砂糖"
        assert payload["verification"]["items"][0]["status"] == "REVIEW"
        assert payload["verification"]["items"][0]["decisionReason"] == "layout_evidence_missing"

        metrics_response = await client.get("/metrics")

    assert metrics_response.status_code == 200
    assert 'backlabel_verify_tasks_total{pipeline_profile="agent_block_vlm",status="succeeded"} 1.0' in metrics_response.text


async def test_verifications_endpoint_supports_expected_full_text_review_flow() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verifications",
            data={
                "documentId": "doc-full-text",
                "debug": "true",
                "expectedFullText": "饮用水，白砂糖",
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
        artifacts_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts")
        items = artifacts_response.json()["items"]
        stage_names = [item["stageName"] for item in items]

    assert payload["verification"]["fullDocument"]["expectedText"] == "饮用水，白砂糖"
    assert payload["verification"]["fullDocument"]["actualText"] == "饮用水，白砂糖"
    assert payload["verification"]["fullDocument"]["status"] == "REVIEW"
    assert payload["verification"]["fullDocument"]["autoPassEligible"] is False
    assert "verification_overlay" in stage_names


async def test_verifications_endpoint_rejects_upload_over_configured_limit(monkeypatch) -> None:
    monkeypatch.setenv("BACKLABEL_MAX_UPLOAD_BYTES", "8")
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verifications",
            data={"expectedFields": '[{"fieldKey":"a","expectedText":"A"}]'},
            files={"file": ("label.png", b"123456789", "image/png")},
        )

    assert response.status_code == 413


async def test_verifications_endpoint_rejects_pdf_upload() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verifications",
            data={
                "documentId": "doc-pass",
                "debug": "true",
                "expectedFields": json.dumps(
                    [{"fieldKey": "ingredients", "expectedText": "饮用水，白砂糖"}],
                    ensure_ascii=False,
                ),
            },
            files={"file": ("label.pdf", PDF_SAMPLE_BYTES, "application/pdf")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "正式核对入口当前仅支持 Adobe 导出的 PNG/JPG 单页大图，SVG/PDF 请改走单独方案"


async def test_verifications_endpoint_rejects_svg_upload() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verifications",
            data={
                "documentId": "doc-pass",
                "debug": "true",
                "expectedFields": json.dumps(
                    [{"fieldKey": "ingredients", "expectedText": "饮用水，白砂糖"}],
                    ensure_ascii=False,
                ),
            },
            files={"file": ("label.svg", b"<svg></svg>", "image/svg+xml")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "正式核对入口当前仅支持 Adobe 导出的 PNG/JPG 单页大图，SVG/PDF 请改走单独方案"
