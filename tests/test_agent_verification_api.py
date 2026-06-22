import asyncio
import json

from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    FieldAgentExecution,
    FieldDecisionOutcome,
    LosslessCropResult,
    ProviderRegionOcrResult,
    RegionCandidate,
)
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.presentation.api import create_app


class StubFieldWorkflowRuntime:
    async def run_field(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        del image_bytes, image_mime_type, trace_id, debug
        candidate = RegionCandidate(
            candidate_id=f"{field_plan.field_key}-candidate-1",
            bounding_box=BoundingBox(left=16, top=54, width=180, height=28),
            score=0.92,
            rationale="第二块更完整，像字段正文区域",
        )
        crop = LosslessCropResult(
            candidate_id=candidate.candidate_id,
            image_bytes=b"crop::candidate",
            image_mime_type="image/png",
            width=180,
            height=28,
            bounding_box=candidate.bounding_box,
        )
        provider_results = [
            ProviderRegionOcrResult(
                provider_name="vllm_a",
                text="饮用水，白砂糖",
                confidence=0.96,
                rationale="主识别结果",
                normalized_text="饮用水,白砂糖",
            ),
            ProviderRegionOcrResult(
                provider_name="vllm_b",
                text="饮用水，白砂糖",
                confidence=0.95,
                rationale="复核结果",
                normalized_text="饮用水,白砂糖",
            ),
        ]
        return FieldAgentExecution(
            field_plan=field_plan,
            candidate_attempts=[[candidate]],
            candidate_matrices=[
                CandidateOcrMatrix(
                    candidate=candidate,
                    crop=crop,
                    provider_results=provider_results,
                )
            ],
            decision=FieldDecisionOutcome(
                field_key=field_plan.field_key,
                recognized_text="饮用水，白砂唐",
                confidence=0.96,
                decision_reason="provider_consensus_selected:1:0.96",
                selected_candidate_id=candidate.candidate_id,
                selected_provider_name="vllm_a",
                bounding_box=candidate.bounding_box,
                provider_results=provider_results,
            ),
            manager_notes="agent-finished",
            stage_metric_payloads=[
                {
                    "stage_name": "field_region_candidates",
                    "provider_name": "field-locator-tool",
                    "status": "succeeded",
                    "duration_ms": 2.0,
                    "block_id": field_plan.field_key,
                    "round_index": 1,
                },
                {
                    "stage_name": "field_provider_matrix",
                    "provider_name": "vllm_a",
                    "status": "succeeded",
                    "duration_ms": 3.0,
                    "block_id": field_plan.field_key,
                    "round_index": None,
                },
            ],
        )


def _build_service() -> VerificationApplicationService:
    return VerificationApplicationService.build_default(
        field_workflow_runtime=StubFieldWorkflowRuntime(),
    )


async def test_agent_verifications_endpoint_returns_verification_payload_and_new_artifacts() -> None:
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
        assert task_payload["taskKind"] == "AGENT_VERIFICATION"
        assert task_payload["pipelineProfile"] == "agent_vlm_only"
        assert task_payload["verification"]["status"] == "FAIL"
        assert task_payload["verification"]["items"][0]["matchedRule"] == "verbatim_match"
        assert task_payload["verification"]["items"][0]["actualText"] == "饮用水，白砂唐"
        assert task_payload["verification"]["items"][0]["recognizedText"] == "饮用水，白砂唐"
        assert task_payload["verification"]["items"][0]["llmCorrectedText"] is None
        assert task_payload["verification"]["items"][0]["mismatchLocation"]["boundingBox"] == {
            "left": 16,
            "top": 54,
            "width": 180,
            "height": 28,
        }
        assert task_payload["verification"]["items"][0]["mismatchLocation"]["diffSpans"] == [
            {
                "type": "replace",
                "expectedText": "糖",
                "actualText": "唐",
                "expectedStart": 6,
                "expectedEnd": 7,
                "actualStart": 6,
                "actualEnd": 7,
            }
        ]

        artifacts_response = await client.get(f"/api/v1/tasks/{payload['taskId']}/artifacts")
        assert artifacts_response.status_code == 200
        artifact_stage_names = [item["stageName"] for item in artifacts_response.json()["items"]]
        assert "agent_prompt_manifest" in artifact_stage_names
        assert "field_region_candidates" in artifact_stage_names
        assert "field_region_crop" in artifact_stage_names
        assert "field_provider_matrix" in artifact_stage_names
        assert "field_referee_decision" in artifact_stage_names
        assert "agent_verification_result" in artifact_stage_names

        metrics_response = await client.get("/metrics")
        assert metrics_response.status_code == 200
        assert 'backlabel_verify_tasks_total{pipeline_profile="agent_vlm_only",status="succeeded"} 1.0' in metrics_response.text
        assert 'backlabel_verify_provider_duration_ms_count{pipeline_profile="agent_vlm_only",provider_name="field-locator-tool",stage_name="field_region_candidates",status="succeeded"} 1.0' in metrics_response.text


async def test_agent_verifications_endpoint_rejects_non_png_jpg_upload() -> None:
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
        assert response.json()["detail"] == "agent_vlm_only 当前仅支持 PNG/JPG 单页图片"
