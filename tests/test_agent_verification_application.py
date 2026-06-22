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
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedField, ExpectedFieldInput, VerificationStatus


class StubFieldWorkflowRuntime:
    def __init__(self, *, review_mode: bool = False) -> None:
        self.review_mode = review_mode
        self.calls: list[dict[str, object]] = []

    async def run_field(
        self,
        *,
        field_plan: AgentFieldPlan,
        expected_field: ExpectedField,
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        self.calls.append(
            {
                "field_plan": field_plan,
                "expected_field": expected_field,
                "image_bytes": image_bytes,
                "image_mime_type": image_mime_type,
                "trace_id": trace_id,
                "debug": debug,
            }
        )
        candidate = RegionCandidate(
            candidate_id=f"{field_plan.field_key}-candidate-1",
            bounding_box=BoundingBox(left=10, top=20, width=180, height=28),
            score=0.92,
            rationale="字段正文区域最完整",
        )
        crop = LosslessCropResult(
            candidate_id=candidate.candidate_id,
            image_bytes=b"crop-bytes",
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
                rationale="主识别结果完整",
                normalized_text="饮用水,白砂糖",
            ),
            ProviderRegionOcrResult(
                provider_name="vllm_b",
                text="饮用水，白砂糖" if not self.review_mode else "饮用水，白砂唐",
                confidence=0.93 if not self.review_mode else 0.42,
                rationale="复核结果",
                normalized_text="饮用水,白砂糖" if not self.review_mode else "饮用水,白砂唐",
            ),
        ]
        decision = FieldDecisionOutcome(
            field_key=field_plan.field_key,
            expected_text=expected_field.expected_text,
            actual_text="饮用水，白砂糖" if not self.review_mode else "饮用水，白砂唐",
            confidence=0.96 if not self.review_mode else 0.42,
            status=VerificationStatus.PASS if not self.review_mode else VerificationStatus.REVIEW,
            matched_rule=expected_field.comparison_rule.value,
            decision_reason="provider_consensus_matched" if not self.review_mode else "referee:provider_conflict",
            comparison_rule=expected_field.comparison_rule,
            selected_candidate_id=candidate.candidate_id,
            selected_provider_name="vllm_a",
            bounding_box=candidate.bounding_box,
            ocr_raw_text="饮用水，白砂糖" if not self.review_mode else "饮用水，白砂唐",
            llm_corrected_text="饮用水，白砂糖" if not self.review_mode else "饮用水，白砂唐",
            disagreeing_providers=[] if not self.review_mode else ["vllm_b"],
            provider_results=provider_results,
        )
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
            decision=decision,
            manager_notes="manager-finished",
            stage_metric_payloads=[
                {
                    "stage_name": "field_region_candidates",
                    "provider_name": "field-locator-tool",
                    "status": "succeeded",
                    "duration_ms": 3.0,
                    "block_id": field_plan.field_key,
                    "round_index": 1,
                },
                {
                    "stage_name": "field_region_crop",
                    "provider_name": "lossless-region-cropper",
                    "status": "succeeded",
                    "duration_ms": 1.0,
                    "block_id": field_plan.field_key,
                    "round_index": None,
                },
                {
                    "stage_name": "field_provider_matrix",
                    "provider_name": "vllm_a",
                    "status": "succeeded",
                    "duration_ms": 5.0,
                    "block_id": field_plan.field_key,
                    "round_index": None,
                },
            ],
        )


async def test_agent_verification_task_uses_field_workflow_runtime_and_never_leaks_expected_text() -> None:
    runtime = StubFieldWorkflowRuntime()
    service = VerificationApplicationService.build_default(field_workflow_runtime=runtime)

    task = await service.submit_agent_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="agent-doc",
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert runtime.calls
    assert hasattr(runtime.calls[0]["field_plan"], "expected_text") is False
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].status == "PASS"
    assert finished_task.verification.items[0].actual_text == "饮用水，白砂糖"


async def test_agent_verification_task_marks_review_when_runtime_returns_review() -> None:
    runtime = StubFieldWorkflowRuntime(review_mode=True)
    service = VerificationApplicationService.build_default(field_workflow_runtime=runtime)

    task = await service.submit_agent_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="agent-doc-review",
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].status == "REVIEW"
    assert "referee" in finished_task.verification.items[0].decision_reason
