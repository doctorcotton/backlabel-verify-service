from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.data.svg_contract_ocr_provider import (
    SvgContractAwareOcrProvider,
)
from backlabel_verify_service.domain.models import (
    ComparisonRule,
    ExpectedField,
    PipelineProfile,
)


class StubFallbackOcrProvider:
    provider_name = "paddleocr-ppocrv5-server"
    model_profile = "ppocrv5-server"

    def __init__(self) -> None:
        self.calls = 0

    async def recognize(self, context: PipelineContext):
        self.calls += 1
        result_cls = __import__("backlabel_verify_service.domain.models", fromlist=["OcrProviderResult"]).OcrProviderResult
        return result_cls(lines=[], artifact_json="{}", summary={"modelProfile": self.model_profile, "lineCount": 0, "avgConfidence": 0.0})


def _build_context(*, source_filename: str | None, source_file_bytes: bytes | None) -> PipelineContext:
    return PipelineContext(
        task_id="task_svg_contract",
        trace_id="trace_svg_contract",
        filename="rendered.png",
        file_bytes=b"png-bytes",
        document_id="doc-pass",
        template_id=None,
        debug=True,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        expected_fields=[
            ExpectedField(
                field_key="ingredients",
                expected_text="配料：水、白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.6,
            )
        ],
        source_filename=source_filename,
        source_file_bytes=source_file_bytes,
        source_content_type="image/svg+xml" if source_filename else None,
    )


async def test_svg_contract_provider_reads_logical_binding_without_calling_fallback() -> None:
    fallback_provider = StubFallbackOcrProvider()
    provider = SvgContractAwareOcrProvider(fallback_ocr_provider=fallback_provider)
    svg_bytes = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<metadata xmlns="" id="pv-text-slot-region-contract">'
        b'{"documentId":"doc_1","logicalBindings":[{"slotId":"slot_ingredients","logicalText":"\\u914d\\u6599\\uff1a\\u6c34\\u3001\\u767d\\u7802\\u7cd6","bbox":{"x":10,"y":20,"width":30,"height":8}}]}'
        b"</metadata></svg>"
    )

    result = await provider.recognize(_build_context(source_filename="sample.svg", source_file_bytes=svg_bytes))

    assert fallback_provider.calls == 0
    assert [line.text for line in result.lines] == ["配料：水、白砂糖"]
    assert result.lines[0].provider_name == "svg-text-slot-contract"
    assert result.summary["source"] == "svg_contract"


async def test_svg_contract_provider_falls_back_when_contract_missing() -> None:
    fallback_provider = StubFallbackOcrProvider()
    provider = SvgContractAwareOcrProvider(fallback_ocr_provider=fallback_provider)

    await provider.recognize(
        _build_context(
            source_filename="sample.svg",
            source_file_bytes=b'<svg xmlns="http://www.w3.org/2000/svg"></svg>',
        )
    )

    assert fallback_provider.calls == 1
