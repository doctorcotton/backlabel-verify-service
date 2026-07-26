import asyncio
import json

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.presentation.api import create_app
from tests.support import build_test_service


async def test_task_report_exposes_structured_steps_and_html() -> None:
    transport = ASGITransport(app=create_app(service=build_test_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verifications",
            data={
                "documentId": "report-doc",
                "expectedFields": json.dumps(
                    [{"fieldKey": "ingredients", "expectedText": "饮用水，白砂糖"}],
                    ensure_ascii=False,
                ),
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )
        assert response.status_code == 202
        task_id = response.json()["taskId"]

        for _ in range(30):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        report_response = await client.get(f"/api/v1/tasks/{task_id}/report")
        assert report_response.status_code == 200
        report = report_response.json()
        assert report["reportVersion"] == "1.0"
        assert report["task"]["taskId"] == task_id
        assert report["steps"]
        assert report["overview"]["checkedFieldCount"] == 1
        assert report["canvas"]["available"] is True

        html_response = await client.get(f"/api/v1/tasks/{task_id}/report.html")
        assert html_response.status_code == 200
        assert html_response.headers["content-type"].startswith("text/html")
        assert "步骤与关键结果" in html_response.text
        assert "第一步任务分发画布" in html_response.text
        assert "dispatchCanvas" in html_response.text
        assert "饮用水" in html_response.text

        artifacts_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts")
        source_artifact = next(item for item in artifacts_response.json()["items"] if item["stageName"] == "source_file")
        source_response = await client.get(f"/api/v1/tasks/{task_id}/artifacts/{source_artifact['artifactId']}/content")
        assert source_response.status_code == 200
        assert source_response.content == b"fake-image"
