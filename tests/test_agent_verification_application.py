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
from backlabel_verify_service.domain.models import ArtifactStoragePointer, BoundingBox, ComparisonRule, ExpectedFieldInput


class StubBlockWorkflowRuntime:
    def __init__(
        self,
        *,
        review_mode: bool = False,
        chunk_id: str = "ingredients",
        chunk_type: str = "ingredients",
        recognized_text: str | None = None,
    ) -> None:
        self.review_mode = review_mode
        self.chunk_id = chunk_id
        self.chunk_type = chunk_type
        self.recognized_text = recognized_text
        self.calls: list[dict[str, object]] = []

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
        self.calls.append(
            {
                "image_bytes": image_bytes,
                "image_mime_type": image_mime_type,
                "task_id": task_id,
                "trace_id": trace_id,
                "debug": debug,
            }
        )
        if task_log_manager is not None:
            task_log_manager.record(
                stage_name="page_layout_plan",
                event_name="chunk_plan_created",
                status="succeeded",
                payload={"chunkCount": 1},
            )
        planned_chunk = PlannedChunk(
            chunk_id=self.chunk_id,
            chunk_type=self.chunk_type,
            bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
            reading_order=1,
            rationale="字段正文区域最完整",
        )
        split_chunk = SplitChunkArtifact(
            chunk_id=self.chunk_id,
            chunk_type=self.chunk_type,
            image_bytes=b"chunk-bytes",
            image_mime_type="image/png",
            width=180,
            height=28,
            bounding_box=BoundingBox(left=10, top=20, width=180, height=28),
            reading_order=1,
            rationale="字段正文区域最完整",
        )
        resolved_text = self.recognized_text or ("饮用水，白砂糖" if not self.review_mode else "饮用水，白砂唐")
        provider_results = [
            ProviderRegionOcrResult(
                provider_name="vllm_a",
                text=resolved_text,
                confidence=0.96,
                rationale="主识别结果完整",
                normalized_text=resolved_text,
            ),
            ProviderRegionOcrResult(
                provider_name="vllm_b",
                text=resolved_text,
                confidence=0.93 if not self.review_mode else 0.42,
                rationale="复核结果",
                normalized_text=resolved_text,
            ),
        ]
        decision = ChunkDecisionOutcome(
            chunk_id=self.chunk_id,
            chunk_type=self.chunk_type,
            recognized_text=resolved_text,
            confidence=0.96 if not self.review_mode else 0.42,
            decision_reason="provider_consensus_selected:2:0.96" if not self.review_mode else "referee:provider_conflict",
            selected_provider_name="vllm_a",
            bounding_box=BoundingBox(left=10, top=20, width=180, height=28),
            reading_order=1,
            disagreeing_providers=[] if not self.review_mode else ["vllm_b"],
            provider_results=provider_results,
        )
        return BlockAgentExecution(
            block_plan=BlockPlan(chunks=[planned_chunk]),
            split_chunks=[split_chunk],
            chunk_matrices=[ChunkOcrMatrix(chunk=split_chunk, provider_results=provider_results)],
            decisions=[decision],
            manager_notes="manager-finished",
            stage_metric_payloads=[
                {
                    "stage_name": "page_layout_plan",
                    "provider_name": "block-manager-agent",
                    "status": "succeeded",
                    "duration_ms": 3.0,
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
                    "duration_ms": 5.0,
                    "block_id": "ingredients",
                    "round_index": None,
                },
            ],
        )


async def test_agent_block_verification_task_uses_block_workflow_runtime_and_never_leaks_expected_text() -> None:
    runtime = StubBlockWorkflowRuntime()
    service = VerificationApplicationService.build_default(block_workflow_runtime=runtime)

    task = await service.submit_agent_block_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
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
    assert "expected_field" not in runtime.calls[0]
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].status == "PASS"
    assert finished_task.verification.items[0].actual_text == "饮用水，白砂糖"
    assert finished_task.verification.items[0].recognized_text == "饮用水，白砂糖"


async def test_agent_block_verification_task_marks_review_when_runtime_returns_review() -> None:
    runtime = StubBlockWorkflowRuntime(review_mode=True)
    service = VerificationApplicationService.build_default(block_workflow_runtime=runtime)

    task = await service.submit_agent_block_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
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
    assert finished_task.verification.items[0].decision_reason == "text_mismatch_but_low_confidence"
    assert finished_task.verification.items[0].recognized_text == "饮用水，白砂唐"
    assert finished_task.verification.items[0].mismatch_location is not None


async def test_agent_block_verification_task_does_not_guess_unmatched_single_chunk() -> None:
    runtime = StubBlockWorkflowRuntime(
        chunk_id="promo_copy",
        chunk_type="promo_copy",
        recognized_text="限时赠饮更好喝",
    )
    service = VerificationApplicationService.build_default(block_workflow_runtime=runtime)

    task = await service.submit_agent_block_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="agent-doc-unmatched",
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].actual_text == ""
    assert finished_task.verification.items[0].recognized_text == ""
    assert finished_task.verification.items[0].decision_reason == "expected_field_missing"


async def test_agent_block_verification_task_reuses_split_chunk_storage_uri_without_duplicate_store() -> None:
    runtime = StubBlockWorkflowRuntime()
    split_chunk = SplitChunkArtifact(
        chunk_id="ingredients",
        chunk_type="ingredients",
        image_bytes=None,
        image_mime_type="image/png",
        width=180,
        height=28,
        bounding_box=BoundingBox(left=10, top=20, width=180, height=28),
        reading_order=1,
        rationale="字段正文区域最完整",
        artifact_id="artifact_chunk_ingredients",
        storage_pointer=ArtifactStoragePointer(
            storage_key="task_manual/artifact_chunk_ingredients",
            storage_uri="memory://artifacts/task_manual/artifact_chunk_ingredients",
            content_length=123,
        ),
    )
    runtime_split_chunk = runtime.run_document

    async def run_document_with_stored_chunk(**kwargs):
        execution = await runtime_split_chunk(**kwargs)
        return BlockAgentExecution(
            block_plan=execution.block_plan,
            split_chunks=[split_chunk],
            chunk_matrices=[ChunkOcrMatrix(chunk=split_chunk, provider_results=execution.chunk_matrices[0].provider_results)],
            decisions=execution.decisions,
            manager_notes=execution.manager_notes,
            stage_metric_payloads=execution.stage_metric_payloads,
        )

    runtime.run_document = run_document_with_stored_chunk  # type: ignore[method-assign]
    service = VerificationApplicationService.build_default(block_workflow_runtime=runtime)

    task = await service.submit_agent_block_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="agent-doc-storage",
        debug=True,
    )
    await service.run_task(task.task_id)
    artifacts = await service.list_artifacts(task.task_id)
    split_artifact = next(item for item in artifacts if item.stage_name == "block_split_execute")

    assert split_artifact.storage_uri == "memory://artifacts/task_manual/artifact_chunk_ingredients"
    assert split_artifact.summary["contentLength"] == 123
