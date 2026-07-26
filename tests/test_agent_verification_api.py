import asyncio
import json

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.application.models import (
    BlockAgentExecution,
    BlockPlan,
    ChunkDecisionOutcome,
    ChunkOcrMatrix,
    PlannedChunk,
    ProviderRegionOcrResult,
    SplitChunkArtifact,
)
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.presentation.api import create_app
from backlabel_verify_service.application.ports import JobQueueSaturatedError


class StubBlockWorkflowRuntime:
    async def run_document(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        task_id: str,
        trace_id: str,
        debug: bool,
        task_log_manager=None,
    ) -> BlockAgentExecution:
        del image_bytes, image_mime_type, task_id, trace_id, debug
        if task_log_manager is not None:
            task_log_manager.record(
                stage_name="page_layout_plan",
                event_name="chunk_plan_created",
                status="succeeded",
                payload={"chunkCount": 1},
            )
        chunk = PlannedChunk(
            chunk_id="ingredients",
            chunk_type="ingredients",
            bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
            reading_order=1,
            rationale="正文块",
        )
        split_chunk = SplitChunkArtifact(
            chunk_id="ingredients",
            chunk_type="ingredients",
            image_bytes=b"chunk::ingredients",
            image_mime_type="image/png",
            width=180,
            height=28,
            bounding_box=BoundingBox(left=16, top=54, width=180, height=28),
            reading_order=1,
            rationale="正文块",
        )
        provider_results = [
            ProviderRegionOcrResult(
                provider_name="vllm_a",
                text="饮用水，白砂唐",
                confidence=0.96,
                rationale="主识别结果",
                normalized_text="饮用水,白砂唐",
            ),
            ProviderRegionOcrResult(
                provider_name="vllm_b",
                text="饮用水，白砂唐",
                confidence=0.95,
                rationale="复核结果",
                normalized_text="饮用水,白砂唐",
            ),
        ]
        return BlockAgentExecution(
            block_plan=BlockPlan(chunks=[chunk]),
            split_chunks=[split_chunk],
            chunk_matrices=[ChunkOcrMatrix(chunk=split_chunk, provider_results=provider_results)],
            decisions=[
                ChunkDecisionOutcome(
                    chunk_id="ingredients",
                    chunk_type="ingredients",
                    recognized_text="饮用水，白砂唐",
                    confidence=0.96,
                    decision_reason="provider_consensus_selected:2:0.96",
                    selected_provider_name="vllm_a",
                    bounding_box=BoundingBox(left=16, top=54, width=180, height=28),
                    reading_order=1,
                    provider_results=provider_results,
                )
            ],
            manager_notes="agent-finished",
            stage_metric_payloads=[
                {
                    "stage_name": "page_layout_plan",
                    "provider_name": "block-manager-agent",
                    "status": "succeeded",
                    "duration_ms": 2.0,
                    "block_id": None,
                    "round_index": None,
                },
                {
                    "stage_name": "block_split_execute",
                    "provider_name": "pillow-block-split-executor",
                    "status": "succeeded",
                    "duration_ms": 1.0,
                    "block_id": None,
                    "round_index": None,
                },
                {
                    "stage_name": "block_region_ocr",
                    "provider_name": "vllm_a",
                    "status": "succeeded",
                    "duration_ms": 3.0,
                    "block_id": "ingredients",
                    "round_index": None,
                },
                {
                    "stage_name": "block_referee_decision",
                    "provider_name": "block-referee",
                    "status": "succeeded",
                    "duration_ms": 1.0,
                    "block_id": "ingredients",
                    "round_index": None,
                },
            ],
        )


def _build_service() -> VerificationApplicationService:
    return VerificationApplicationService.build_default(
        block_workflow_runtime=StubBlockWorkflowRuntime(),
    )


async def test_agent_verifications_endpoint_returns_block_verification_payload_and_new_artifacts() -> None:
    transport = ASGITransport(app=create_app(service=_build_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/agent-verifications",
            data={
                "documentId": "doc-agent-pass",
                "debug": "true",
                "expectedFields": json.dumps(
                    [
                        {
                            "fieldKey": "ingredients",
                            "expectedText": "饮用水，白砂糖",
                            "required": True,
                            "reviewConfidenceThreshold": 0.6,
                        }
                    ],
                    ensure_ascii=False,
                ),
            },
            files={"file": ("label.png", b"fake-agent-image", "image/png")},
        )

        assert response.status_code == 202
        payload = response.json()
        assert payload["taskId"]
        assert response.headers["x-trace-id"] == payload["traceId"]

        task_response = None
        for _ in range(20):
            task_response = await client.get(f"/api/v1/tasks/{payload['taskId']}")
            if task_response.json()["status"] == "SUCCEEDED":
                break
            await asyncio.sleep(0.01)

        assert task_response is not None
        task_payload = task_response.json()
        assert task_payload["taskKind"] == "AGENT_BLOCK_VERIFICATION"
        assert task_payload["pipelineProfile"] == "agent_block_vlm"
        assert task_payload["verification"]["status"] == "REVIEW"
        assert task_payload["verification"]["items"][0]["matchedRule"] == "verbatim_match"
        assert task_payload["verification"]["items"][0]["actualText"] == "饮用水，白砂唐"
        assert task_payload["verification"]["items"][0]["recognizedText"] == "饮用水，白砂唐"

        artifacts_response = await client.get(f"/api/v1/tasks/{payload['taskId']}/artifacts")
        assert artifacts_response.status_code == 200
        artifact_stage_names = [item["stageName"] for item in artifacts_response.json()["items"]]
        assert "agent_prompt_manifest" in artifact_stage_names
        assert "page_layout_plan" in artifact_stage_names
        assert "block_split_execute" in artifact_stage_names
        assert "block_provider_matrix" in artifact_stage_names
        assert "block_referee_decision" in artifact_stage_names
        assert "task_log" in artifact_stage_names
        assert "agent_verification_result" in artifact_stage_names

        metrics_response = await client.get("/metrics")
        assert metrics_response.status_code == 200
        assert 'backlabel_verify_tasks_total{pipeline_profile="agent_block_vlm",status="succeeded"} 1.0' in metrics_response.text
        assert 'backlabel_verify_provider_duration_ms_count{pipeline_profile="agent_block_vlm",provider_name="block-manager-agent",stage_name="page_layout_plan",status="succeeded"} 1.0' in metrics_response.text


async def test_agent_verifications_endpoint_rejects_svg_upload() -> None:
    transport = ASGITransport(app=create_app(service=_build_service()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/agent-verifications",
            data={
                "documentId": "doc-agent-svg",
                "debug": "true",
                "expectedFields": json.dumps(
                    [{"fieldKey": "ingredients", "expectedText": "饮用水，白砂糖"}],
                    ensure_ascii=False,
                ),
            },
            files={"file": ("label.svg", b"<svg />", "image/svg+xml")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "正式核对入口当前仅支持 Adobe 导出的 PNG/JPG 单页大图，SVG/PDF 请改走单独方案"


class _SaturatedService:
    async def submit_agent_block_verification_task(self, **_kwargs):
        raise JobQueueSaturatedError("task_queue_saturated")

    def render_metrics(self) -> str:
        return ""


async def test_agent_verifications_endpoint_returns_503_when_queue_is_full() -> None:
    transport = ASGITransport(app=create_app(service=_SaturatedService()))
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/agent-verifications",
            data={"expectedFields": '[{"fieldKey":"a","expectedText":"A"}]'},
            files={"file": ("label.png", b"image", "image/png")},
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["code"] == "task_queue_saturated"
