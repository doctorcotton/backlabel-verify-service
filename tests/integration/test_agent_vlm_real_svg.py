from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import ComparisonRule, ExpectedFieldInput

if os.getenv("RUN_LIVE_VLM") != "1":
    pytestmark = pytest.mark.skip(reason="未设置 RUN_LIVE_VLM=1，跳过 agent_vlm_only 真实背标集成测试")
elif not (os.getenv("AGENT_MANAGER_API_KEY") or os.getenv("OPENAI_API_KEY")):
    pytestmark = pytest.mark.skip(reason="未设置 AGENT_MANAGER_API_KEY 或 OPENAI_API_KEY，跳过 agent_vlm_only 真实背标集成测试")
else:
    pytestmark = [pytest.mark.live_vlm, pytest.mark.real_file]

REAL_BACKLABEL_PNG = Path("eval/agent_vlm_verbatim/samples/qingning_sugar_backlabel.png")
EXPECTED_INGREDIENTS_TEXT = (
    "配料：水、白砂糖、食用葡萄糖、青柠檬浓缩汁、维生素B6、烟酰胺、食用\n"
    "盐、氯化钾、葡萄糖酸锌、柠檬酸、柠檬酸钠、冰醋酸、三氯蔗糖、食用香精"
)


@pytest.mark.live_vlm
@pytest.mark.real_file
async def test_agent_vlm_real_backlabel_returns_recognized_text_and_bbox(monkeypatch) -> None:
    # 该图右侧文字密度高，验收固定使用足够的定位分辨率，避免本地低细节配置导致错框。
    monkeypatch.setenv("AGENT_DETECT_MAX_SIDE", "2400")
    monkeypatch.setenv("AGENT_LOCATOR_IMAGE_DETAIL", "high")
    service = VerificationApplicationService.build_agent_field_eval()
    file_bytes = REAL_BACKLABEL_PNG.read_bytes()

    task = await service.submit_agent_verification_task(
        filename=REAL_BACKLABEL_PNG.name,
        file_bytes=file_bytes,
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text=EXPECTED_INGREDIENTS_TEXT,
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="real-backlabel-ingredients",
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.verification is not None
    item = finished_task.verification.items[0]
    prompt_manifest_summary = next(
        artifact.summary
        for artifact in finished_task.artifacts
        if artifact.stage_name == "agent_prompt_manifest"
    )
    print(
        json.dumps(
            {
                "recognizedText": item.recognized_text,
                "recognizedTextRepr": repr(item.recognized_text),
                "expectedTextRepr": repr(EXPECTED_INGREDIENTS_TEXT),
                "diffs": item.diffs,
                "status": item.status.value,
                "manifestDigest": prompt_manifest_summary["manifestDigest"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    assert item.status.value == "PASS"
    assert item.recognized_text == EXPECTED_INGREDIENTS_TEXT
    assert item.evidence is not None
    assert item.evidence.bounding_box is not None
    assert item.evidence.bounding_box.width > 0
    assert item.evidence.bounding_box.height > 0
