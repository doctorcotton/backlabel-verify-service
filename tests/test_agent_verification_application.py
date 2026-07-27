from backlabel_verify_service.application.models import (
    AgentRuntimeEngine,
    BlockAgentExecution,
    BlockPlan,
    ChunkDecisionOutcome,
    ChunkOcrMatrix,
    PlannedChunk,
    ProviderRegionOcrResult,
    SplitChunkArtifact,
    StageMetricRecord,
)
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import (
    ArtifactStoragePointer,
    BoundingBox,
    ComparisonRule,
    ExpectedFieldInput,
)


class StubBlockWorkflowRuntime:
    def __init__(
        self,
        *,
        review_mode: bool = False,
        chunk_id: str = "ingredients",
        chunk_type: str = "ingredients",
        recognized_text: str | None = None,
        multi_block_texts: list[str] | None = None,
    ) -> None:
        self.review_mode = review_mode
        self.chunk_id = chunk_id
        self.chunk_type = chunk_type
        self.recognized_text = recognized_text
        self.multi_block_texts = list(multi_block_texts or [])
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
        agent_runtime_engine=None,
        field_keys=None,
    ) -> BlockAgentExecution:
        del agent_runtime_engine, field_keys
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
        resolved_texts = self.multi_block_texts or [self.recognized_text or ("饮用水，白砂糖" if not self.review_mode else "饮用水，白砂唐")]
        planned_chunks = []
        split_chunks = []
        chunk_matrices = []
        decisions = []
        for index, resolved_text in enumerate(resolved_texts, start=1):
            chunk_id = self.chunk_id if len(resolved_texts) == 1 else f"text_block_{index}"
            chunk_type = self.chunk_type if len(resolved_texts) == 1 else "text"
            planned_chunk = PlannedChunk(
                chunk_id=chunk_id,
                chunk_type=chunk_type,
                bounding_box=BoundingBox(left=0.1, top=0.1 * index, width=0.7, height=0.08),
                reading_order=index,
                rationale="全文块区域",
            )
            split_chunk = SplitChunkArtifact(
                chunk_id=chunk_id,
                chunk_type=chunk_type,
                image_bytes=f"chunk-bytes-{index}".encode("utf-8"),
                image_mime_type="image/png",
                width=480,
                height=42,
                bounding_box=BoundingBox(left=10, top=20 * index, width=480, height=42),
                reading_order=index,
                rationale="全文块区域",
            )
            provider_results = [
                ProviderRegionOcrResult(
                    provider_name="vllm_a",
                    text=resolved_text,
                    confidence=0.96 if not self.review_mode else 0.42,
                    rationale="主识别结果完整",
                    normalized_text=resolved_text,
                    unresolved_ambiguities=["糖/唐"] if self.review_mode else [],
                ),
                ProviderRegionOcrResult(
                    provider_name="vllm_b",
                    text=resolved_text,
                    confidence=0.93 if not self.review_mode else 0.41,
                    rationale="复核结果",
                    normalized_text=resolved_text,
                ),
            ]
            decision = ChunkDecisionOutcome(
                chunk_id=chunk_id,
                chunk_type=chunk_type,
                recognized_text=resolved_text,
                confidence=0.96 if not self.review_mode else 0.42,
                decision_reason="provider_consensus_selected:2:0.96" if not self.review_mode else "referee:provider_conflict",
                selected_provider_name="vllm_a",
                bounding_box=BoundingBox(left=10, top=20 * index, width=480, height=42),
                reading_order=index,
                disagreeing_providers=[] if not self.review_mode else ["vllm_b"],
                provider_results=provider_results,
            )
            planned_chunks.append(planned_chunk)
            split_chunks.append(split_chunk)
            chunk_matrices.append(ChunkOcrMatrix(chunk=split_chunk, provider_results=provider_results))
            decisions.append(decision)
        return BlockAgentExecution(
            block_plan=BlockPlan(chunks=planned_chunks),
            split_chunks=split_chunks,
            chunk_matrices=chunk_matrices,
            decisions=decisions,
            manager_notes="manager-finished",
            stage_metrics=[
                StageMetricRecord("page_layout_plan", "block-manager-agent", "succeeded", 3.0),
                StageMetricRecord("block_split_execute", "pillow-block-split-executor", "succeeded", 1.0),
                StageMetricRecord("block_region_ocr", "vllm_a", "succeeded", 5.0, block_id=self.chunk_id),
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
    assert finished_task.verification.items[0].status == "REVIEW"
    assert finished_task.verification.items[0].decision_reason == "layout_evidence_missing"
    assert finished_task.verification.items[0].actual_text == "饮用水，白砂糖"
    assert finished_task.verification.items[0].recognized_text == "饮用水，白砂糖"


async def test_agent_block_task_persists_selected_runtime_engine(
    monkeypatch,
) -> None:
    monkeypatch.setenv("BACKLABEL_AGENT_RUNTIME_ENGINE", "pi_agent")
    runtime = StubBlockWorkflowRuntime()
    service = VerificationApplicationService.build_default(
        block_workflow_runtime=runtime
    )

    task = await service.submit_agent_block_verification_task(
        filename="agent-label.png",
        file_bytes=b"agent-image",
        content_type="image/png",
        expected_fields=[],
        document_id="agent-doc-runtime",
        debug=False,
    )

    assert task.agent_runtime_engine is AgentRuntimeEngine.PI_AGENT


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
    assert finished_task.verification.items[0].decision_reason == "provider_ambiguity_unresolved"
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
    assert finished_task.verification.items[0].decision_reason == "semantic_text_not_exact"


async def test_agent_block_verification_task_builds_full_document_review_and_overlay_artifact() -> None:
    runtime = StubBlockWorkflowRuntime(
        multi_block_texts=["第一行配料：饮用水", "第二行配料：白砂唐"],
        review_mode=True,
    )
    service = VerificationApplicationService.build_default(block_workflow_runtime=runtime)

    task = await service.submit_verification_task(
        filename="adobe-export.png",
        file_bytes=b"big-image",
        content_type="image/png",
        expected_fields=[],
        expected_full_text="第一行配料：饮用水\n第二行配料：白砂糖",
        document_id="full-doc",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.verification is not None
    assert finished_task.transcription is not None
    assert finished_task.transcription.full_text == "第一行配料：饮用水\n第二行配料：白砂唐"
    assert finished_task.verification.full_document is not None
    assert finished_task.verification.full_document.status == "REVIEW"
    assert finished_task.verification.full_document.auto_pass_eligible is False
    assert finished_task.verification.full_document.overlay_summary is not None
    assert finished_task.verification.full_document.overlay_summary.suspicious_block_count >= 1
    assert finished_task.verification.full_document.review_items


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
            stage_metrics=execution.stage_metrics,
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
