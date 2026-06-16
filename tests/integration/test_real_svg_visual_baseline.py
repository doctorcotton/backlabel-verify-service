from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.layout_aware_ocr_provider import LayoutAwareOcrProvider
from backlabel_verify_service.data.paddle_ocr_provider import PaddleOcrProvider
from backlabel_verify_service.domain.models import ComparisonRule, ExpectedField
from backlabel_verify_service.presentation.api import create_app

if os.getenv("RUN_REAL_FILE") != "1":
    pytestmark = pytest.mark.skip(reason="未设置 RUN_REAL_FILE=1，跳过真实文件视觉基线测试")
else:
    pytestmark = pytest.mark.real_file


SVG_SAMPLE_PATH = Path(
    "tests/红包电解质水-有糖版-标签-青柠6.0-ZHA-202501223-制表符、取消串联 (2).svg"
)
EXPECTED_FIELDS_PATH = Path("tests/fixtures/real_svg_backlabel_expected.json")


class RealSvgExpectedFieldProvider:
    def __init__(self, expected_fields_path: Path) -> None:
        self._expected_fields_path = expected_fields_path

    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        payload = json.loads(self._expected_fields_path.read_text(encoding="utf-8"))
        return [
            ExpectedField(
                field_key=item["fieldKey"],
                expected_text=item["expectedText"],
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.99,
            )
            for item in payload["fields"]
        ]


async def test_real_svg_visual_baseline_reports_current_accuracy() -> None:
    expected_payload = json.loads(EXPECTED_FIELDS_PATH.read_text(encoding="utf-8"))
    expected_field_count = len(expected_payload["fields"])

    service = VerificationApplicationService.build_default(
        expected_field_provider=RealSvgExpectedFieldProvider(EXPECTED_FIELDS_PATH),
        ocr_provider=LayoutAwareOcrProvider(fallback_ocr_provider=PaddleOcrProvider()),
    )
    transport = ASGITransport(app=create_app(service=service))

    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verify",
            data={
                "documentId": "real-svg-visual-baseline",
                "pipelineProfile": "ocr_only",
                "debug": "true",
            },
            files={"file": (SVG_SAMPLE_PATH.name, SVG_SAMPLE_PATH.read_bytes(), "image/svg+xml")},
        )

        assert response.status_code == 202
        task_id = response.json()["taskId"]

        payload: dict[str, object] | None = None
        for _ in range(30):
            task_response = await client.get(f"/api/v1/tasks/{task_id}")
            payload = task_response.json()
            if payload["status"] in {"SUCCEEDED", "FAILED"}:
                break
            await asyncio.sleep(0.5)

    assert payload is not None
    assert payload["status"] == "SUCCEEDED"
    assert payload["report"]["summary"]["checkedFieldCount"] == expected_field_count

    print("纯视觉基线结果：")
    print(json.dumps(payload["report"]["summary"], ensure_ascii=False))
    for item in payload["report"]["items"]:
        print(
            f"[{item['fieldKey']}] {item['status']} "
            f"provider={item['evidence']['providerName']} "
            f"reason={item['decisionReason']}"
        )
