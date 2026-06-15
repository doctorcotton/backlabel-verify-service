from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import BoundingBox, OcrProviderResult, RecognizedTextLine, TextPostProcessResult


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
        context: PipelineContext,
    ) -> TextPostProcessResult:
        return TextPostProcessResult(
            text=ocr_text.replace("唐", "糖"),
            confidence=0.98,
            provider_name=self.provider_name,
        )


def build_test_service() -> VerificationApplicationService:
    return VerificationApplicationService.build_default(
        ocr_provider=StubPaddleOcrProvider(),
        text_post_processor=StubTextPostProcessor(),
    )
