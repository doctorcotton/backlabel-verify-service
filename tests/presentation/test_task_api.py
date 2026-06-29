import json
import asyncio

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.presentation.api import create_app
from tests.support import build_test_service


async def test_get_task_response_contains_timestamps_and_artifact_index() -> None:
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
        assert "createdAt" in payload
        assert "startedAt" in payload
        assert "finishedAt" in payload
        assert "error" in payload
        assert "verification" in payload
        assert payload["verification"] is not None
