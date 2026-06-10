import asyncio

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.presentation.api import create_app


async def test_verify_flow_returns_async_task_and_queryable_result() -> None:
    transport = ASGITransport(app=create_app())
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
        assert payload["report"]["status"] == "PASS"
        assert payload["report"]["pipelineProfile"] == "ocr_then_llm"
        assert payload["report"]["items"][0]["ocrRawText"] == "饮用水，白砂唐"
        assert payload["report"]["items"][0]["llmCorrectedText"] == "饮用水，白砂糖"

        artifacts_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts")
        assert artifacts_response.status_code == 200
        assert artifacts_response.headers["x-trace-id"] == payload["traceId"]
        assert len(artifacts_response.json()["items"]) == 5

        metrics_response = await client.get("/metrics")
        assert metrics_response.status_code == 200
        assert metrics_response.headers["content-type"].startswith("text/plain")
        assert 'backlabel_verify_tasks_total{pipeline_profile="ocr_then_llm",status="succeeded"} 1.0' in metrics_response.text
        assert 'backlabel_verify_provider_duration_ms_count{pipeline_profile="ocr_then_llm",provider_name="mock-llm",stage_name="llm_structuring",status="succeeded"} 1.0' in metrics_response.text


async def test_pipelines_endpoint_and_benchmark_endpoint_return_supported_profiles() -> None:
    transport = ASGITransport(app=create_app())
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        pipelines_response = await client.get("/api/v1/pipelines")
        assert pipelines_response.status_code == 200
        assert pipelines_response.json()["items"] == [
            {"pipelineProfile": "ocr_only", "providers": ["mock-rasterizer", "mock-roi", "mock-ocr"]},
            {"pipelineProfile": "vlm_only", "providers": ["mock-rasterizer", "mock-roi", "mock-vlm"]},
            {"pipelineProfile": "ocr_then_llm", "providers": ["mock-rasterizer", "mock-roi", "mock-ocr", "mock-llm"]},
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
