from __future__ import annotations

from backlabel_verify_service.application.ports import (
    BlockCropper,
    BlockWorkflowRuntime,
    FieldWorkflowRuntime,
    OcrProvider,
    StructuredDocumentParser,
    TextPostProcessor,
    VisionModelClient,
)
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import (
    BoundingBox,
    OcrProviderResult,
    RecognizedTextLine,
    TextPostProcessResult,
)


class StubPaddleOcrProvider:
    provider_name = "paddleocr-ppocrv5-server"
    model_profile = "ppocrv5-server"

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


def build_test_service(
    *,
    ocr_provider: OcrProvider | None = None,
    block_ocr_provider: OcrProvider | None = None,
    structured_document_parser: StructuredDocumentParser | None = None,
    block_cropper: BlockCropper | None = None,
    text_post_processor: TextPostProcessor | None = None,
    consensus_vision_clients: list[VisionModelClient] | None = None,
    consensus_block_segmenter=None,
    consensus_judge=None,
    field_workflow_runtime: FieldWorkflowRuntime | None = None,
    block_workflow_runtime: BlockWorkflowRuntime | None = None,
) -> VerificationApplicationService:
    return VerificationApplicationService.build_default(
        ocr_provider=ocr_provider or StubPaddleOcrProvider(),
        block_ocr_provider=block_ocr_provider,
        structured_document_parser=structured_document_parser,
        block_cropper=block_cropper,
        text_post_processor=text_post_processor or StubTextPostProcessor(),
        consensus_vision_clients=consensus_vision_clients,
        consensus_block_segmenter=consensus_block_segmenter,
        consensus_judge=consensus_judge,
        field_workflow_runtime=field_workflow_runtime,
        block_workflow_runtime=block_workflow_runtime,
    )
