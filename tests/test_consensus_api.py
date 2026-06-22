import asyncio

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.presentation.api import create_app
from tests.support import StubVisionModelClient, build_test_service


async def test_consensus_transcriptions_endpoint_returns_consensus_payload() -> None:
    transport = ASGITransport(
        app=create_app(
            service=build_test_service(
                consensus_vision_clients=[
                    StubVisionModelClient("vllm_a", ['{"text":"净含量：600mL","confidence":0.97}']),
                    StubVisionModelClient("vllm_b", ['{"text":"净含量:600ml","confidence":0.96}']),
                    StubVisionModelClient("kimi", ['{"text":"净含量：600mL ","confidence":0.98}']),
                ]
            )
        )
    )

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/consensus-transcriptions",
            data={
                "documentId": "doc-consensus-api",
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
        assert payload["taskKind"] == "CONSENSUS_TRANSCRIPTION"
        assert payload["transcription"] is None
        assert payload["verification"] is None
        assert payload["consensusTranscription"]["summary"]["totalBlockCount"] == 1
        assert payload["consensusTranscription"]["summary"]["agreedBlockCount"] == 1
        assert payload["consensusTranscription"]["blocks"][0]["consensusStatus"] == "AGREED"
        assert payload["consensusTranscription"]["blocks"][0]["candidates"][0]["providerName"] == "vllm_a"


async def test_consensus_transcriptions_endpoint_rejects_svg_upload() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/consensus-transcriptions",
            data={"documentId": "doc-consensus-svg"},
            files={"file": ("label.svg", b"<svg></svg>", "image/svg+xml")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "共识转写当前仅支持 PNG/JPG 单页图片"
