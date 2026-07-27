from __future__ import annotations

from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    BlockAgentExecution,
    BlockPlan,
    CandidateOcrMatrix,
    ChunkDecisionOutcome,
    ChunkOcrMatrix,
    DocumentCapturePlan,
    DocumentCapturePlanField,
    DocumentFieldCaptureBundle,
    FieldAgentExecution,
    FieldDecisionOutcome,
    LosslessCropResult,
    PlannedChunk,
    PlannedFieldCapture,
    PreparedFieldCapture,
    ProviderRegionOcrResult,
    RegionCandidate,
    SplitChunkArtifact,
    StageMetricRecord,
)
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.ports import (
    BlockCropper,
    BlockWorkflowRuntime,
    ExpectedFieldProvider,
    FieldWorkflowRuntime,
    OcrProvider,
    StructuredDocumentParser,
    TextPostProcessor,
    VisionModelClient,
)
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ComparisonRule,
    ExpectedField,
    OcrProviderResult,
    RecognizedTextLine,
    TextPostProcessResult,
)


class StubOcrProvider:
    provider_name = "stub-ocr"
    model_profile = "stub-ocr"

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        return OcrProviderResult(
            lines=[
                RecognizedTextLine(
                    text="饮用水，白砂唐",
                    confidence=0.93,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=11, top=22, width=77, height=18),
                    polygon=((11, 22), (88, 22), (88, 40), (11, 40)),
                )
            ],
            artifact_json='{"rec_texts":["饮用水，白砂唐"],"rec_scores":[0.93]}',
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": 0.93,
            },
        )


class StubTextPostProcessor:
    provider_name = "mock-llm"

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[RecognizedTextLine],
    ) -> TextPostProcessResult:
        del field_key, ocr_confidence, evidence_bbox, context, recognized_lines
        return TextPostProcessResult(
            text=ocr_text.replace("唐", "糖"),
            confidence=0.98,
            provider_name=self.provider_name,
        )


class StubVisionModelClient:
    def __init__(self, provider_name: str, responses: list[str]) -> None:
        self.provider_name = provider_name
        self._responses = list(responses)
        self.requests: list[object] = []

    async def generate_json(self, request) -> object:
        self.requests.append(request)
        if not self._responses:
            raise RuntimeError(f"{self.provider_name} 没有更多 stub 响应")
        from backlabel_verify_service.application.models import VisionModelResponse

        return VisionModelResponse(output_text=self._responses.pop(0))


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
        agent_runtime_engine=None,
        field_keys=None,
    ) -> BlockAgentExecution:
        del (
            image_bytes,
            image_mime_type,
            task_id,
            trace_id,
            debug,
            agent_runtime_engine,
            field_keys,
        )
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
                text="饮用水，白砂糖",
                confidence=0.98,
                rationale="主识别结果",
                normalized_text="饮用水，白砂糖",
            ),
            ProviderRegionOcrResult(
                provider_name="vllm_b",
                text="饮用水，白砂糖",
                confidence=0.96,
                rationale="复核结果",
                normalized_text="饮用水，白砂糖",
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
                    recognized_text="饮用水，白砂糖",
                    confidence=0.98,
                    decision_reason="provider_consensus_selected:2:0.98",
                    selected_provider_name="vllm_a",
                    bounding_box=BoundingBox(left=16, top=54, width=180, height=28),
                    reading_order=1,
                    provider_results=provider_results,
                )
            ],
            manager_notes="agent-finished",
            stage_metrics=[
                StageMetricRecord("page_layout_plan", "block-manager-agent", "succeeded", 2.0),
                StageMetricRecord("block_split_execute", "pillow-block-split-executor", "succeeded", 1.0),
                StageMetricRecord("block_region_ocr", "vllm_a", "succeeded", 3.0, block_id="ingredients"),
                StageMetricRecord("block_referee_decision", "block-referee", "succeeded", 1.0, block_id="ingredients"),
            ],
        )


class StubDocumentFieldCaptureRuntime:
    async def prepare_document(
        self,
        *,
        field_plans: list[AgentFieldPlan],
        image_bytes: bytes,
        image_mime_type: str,
        trace_id: str,
        debug: bool,
    ) -> DocumentFieldCaptureBundle:
        del image_bytes, image_mime_type, trace_id, debug
        prepared_fields: list[PreparedFieldCapture] = []
        plan_fields: list[DocumentCapturePlanField] = []
        for field_plan in field_plans:
            candidate = RegionCandidate(
                candidate_id="candidate-1",
                bounding_box=BoundingBox(left=10, top=20, width=120, height=36),
                score=0.95,
                rationale="字段正文区域最完整",
            )
            crop = LosslessCropResult(
                candidate_id=candidate.candidate_id,
                image_bytes=b"fixture-crop",
                image_mime_type="image/png",
                width=120,
                height=36,
                bounding_box=candidate.bounding_box,
            )
            prepared_fields.append(
                PreparedFieldCapture(
                    field_plan=field_plan,
                    candidate_attempts=[[candidate]],
                    planned_captures=[PlannedFieldCapture(candidate=candidate, crop=crop)],
                )
            )
            plan_fields.append(DocumentCapturePlanField(field_key=field_plan.field_key, candidates=[candidate]))
        return DocumentFieldCaptureBundle(
            plan=DocumentCapturePlan(fields=plan_fields),
            prepared_fields=prepared_fields,
            stage_metrics=[
                StageMetricRecord("document_field_capture_plan", "document-field-capture-planner", "succeeded", 1.0)
            ],
            capture_sheet_png=b"sheet-png",
        )


class StubFieldWorkflowRuntime:
    async def run_field(
        self,
        *,
        field_capture: PreparedFieldCapture,
        trace_id: str,
        debug: bool,
    ) -> FieldAgentExecution:
        del trace_id, debug
        candidate = field_capture.planned_captures[0].candidate
        crop = field_capture.planned_captures[0].crop
        assert crop is not None
        provider_results = [
            ProviderRegionOcrResult(
                provider_name="vllm_a",
                text="饮用水，白砂糖",
                confidence=0.96,
                rationale="主识别结果",
                normalized_text="饮用水，白砂糖",
            )
        ]
        return FieldAgentExecution(
            field_plan=field_capture.field_plan,
            candidate_attempts=field_capture.candidate_attempts,
            candidate_matrices=[CandidateOcrMatrix(candidate=candidate, crop=crop, provider_results=provider_results)],
            decision=FieldDecisionOutcome(
                field_key=field_capture.field_plan.field_key,
                recognized_text="饮用水，白砂糖",
                confidence=0.96,
                decision_reason="provider_consensus_selected:1:0.96",
                selected_candidate_id=candidate.candidate_id,
                selected_provider_name="vllm_a",
                bounding_box=candidate.bounding_box,
                provider_results=provider_results,
            ),
            manager_notes="fixture-eval",
            stage_metrics=[
                StageMetricRecord(
                    "field_provider_matrix",
                    "vllm_a",
                    "succeeded",
                    1.0,
                    block_id=field_capture.field_plan.field_key,
                )
            ],
        )


class RecordingExpectedFieldProvider:
    def __init__(self, fields: list[ExpectedField] | None = None) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self._fields = list(
            fields
            or [
                ExpectedField(
                    field_key="ingredients",
                    expected_text="饮用水，白砂糖",
                    comparison_rule=ComparisonRule.VERBATIM_MATCH,
                    review_confidence_threshold=0.6,
                )
            ]
        )

    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        self.calls.append((document_id, template_id))
        return list(self._fields)


def build_test_service(
    *,
    expected_field_provider: ExpectedFieldProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    block_ocr_provider: OcrProvider | None = None,
    structured_document_parser: StructuredDocumentParser | None = None,
    block_cropper: BlockCropper | None = None,
    text_post_processor: TextPostProcessor | None = None,
    consensus_vision_clients: list[VisionModelClient] | None = None,
    consensus_block_segmenter=None,
    consensus_judge=None,
    document_field_capture_runtime=None,
    field_workflow_runtime: FieldWorkflowRuntime | None = None,
    block_workflow_runtime: BlockWorkflowRuntime | None = None,
    enable_agent_field_runtime: bool = False,
) -> VerificationApplicationService:
    builder = (
        VerificationApplicationService.build_agent_field_eval
        if enable_agent_field_runtime
        else VerificationApplicationService.build_default
    )
    return builder(
        expected_field_provider=expected_field_provider,
        ocr_provider=ocr_provider or StubOcrProvider(),
        block_ocr_provider=block_ocr_provider,
        structured_document_parser=structured_document_parser,
        block_cropper=block_cropper,
        text_post_processor=text_post_processor or StubTextPostProcessor(),
        consensus_vision_clients=consensus_vision_clients,
        consensus_block_segmenter=consensus_block_segmenter,
        consensus_judge=consensus_judge,
        document_field_capture_runtime=document_field_capture_runtime or StubDocumentFieldCaptureRuntime(),
        field_workflow_runtime=field_workflow_runtime,
        block_workflow_runtime=block_workflow_runtime or StubBlockWorkflowRuntime(),
    )
