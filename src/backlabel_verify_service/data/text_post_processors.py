from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import TextPostProcessResult


class MockTextPostProcessor:
    # 首期先保留轻量纠错占位，后续替换成真实 LLM 时不动 OCR 侧代码。
    provider_name = "mock-llm"

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        context: PipelineContext,
    ) -> TextPostProcessResult:
        corrected_text = ocr_text.replace("唐", "糖")
        return TextPostProcessResult(
            text=corrected_text,
            confidence=0.98 if corrected_text != ocr_text else 0.96,
            provider_name=self.provider_name,
        )
