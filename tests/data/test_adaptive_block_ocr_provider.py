import io
import json

from PIL import Image, ImageDraw

from backlabel_verify_service.application.models import BlockOcrHint, BlockTextSpan
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.data.adaptive_block_ocr_provider import (
    AdaptiveBlockOcrProvider,
)
from backlabel_verify_service.domain.models import (
    BoundingBox,
    OcrProviderResult,
    PipelineProfile,
    RecognizedTextLine,
)


class StubBaseBlockOcrProvider:
    provider_name = "stub-paddle"
    model_profile = "stub-profile"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        self.calls.append(context.filename)
        route_name = self._route_name(context.filename)
        payload = _payload_by_route(route_name)
        line = RecognizedTextLine(
            text=payload["text"],
            confidence=payload["confidence"],
            provider_name=self.provider_name,
            bounding_box=BoundingBox(left=10, top=10, width=120, height=24),
            polygon=((10, 10), (130, 10), (130, 34), (10, 34)),
        )
        return OcrProviderResult(
            lines=[line],
            artifact_json=json.dumps({"route": route_name, "text": payload["text"]}, ensure_ascii=False),
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": payload["confidence"],
            },
        )

    def _route_name(self, filename: str) -> str:
        stem = filename.rsplit(".", 1)[0]
        return stem.split("__", 1)[1] if "__" in stem else "original"


def _payload_by_route(route_name: str) -> dict[str, object]:
    payloads = {
        "original": {
            "text": "品名：外星人电解质水\n110902000206\n可回收材质，记得垃圾分类哦！BQ-WXRDJZS-DT600-QN-ZHA-6.0",
            "confidence": 0.95,
        },
        "enhanced_full": {
            "text": "品名：外星人电解质水\n110902000206\n可回收材质，记得垃圾分类哦！BQ-WXRDJZS-DT600-QN-ZHA-6.0",
            "confidence": 0.94,
        },
        "text_column_crop": {
            "text": "品名：外星人电解",
            "confidence": 0.97,
        },
        "row_aware_reflow": {
            "text": "品名：外星人电解质水低糖电解质饮料青柠口味\n配料：水、白砂糖、食用葡萄糖\n可回收材质，记得垃圾分类哦！",
            "confidence": 0.97,
        },
        "barcode_digits_zone": {
            "text": "6937003766315",
            "confidence": 0.99,
        },
        "bottom_right_info_zone": {
            "text": "元气森林 出品 BQ-WXRDJZS-DT600-QN-ZHA-6.0",
            "confidence": 0.96,
        },
    }
    return payloads[route_name]


def _build_context(file_bytes: bytes, *, mineru_text: str = "外星人电解质水低糖电解质饮料青柠口味") -> PipelineContext:
    return PipelineContext(
        task_id="task",
        trace_id="trace",
        filename="block.png",
        file_bytes=file_bytes,
        document_id="doc",
        template_id=None,
        debug=True,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        expected_fields=[],
        block_ocr_hint=BlockOcrHint(
            block_id="block-1",
            block_type="text",
            fallback_reason="low_text_confidence",
            page_number=1,
            reading_order=3,
            bounding_box=BoundingBox(left=24, top=80, width=240, height=90),
            mineru_text=mineru_text,
            mineru_confidence=0.41,
            spans=[
                BlockTextSpan(text="外星人电解质水低糖电解质饮料", bounding_box=BoundingBox(left=24, top=80, width=200, height=22)),
                BlockTextSpan(text="青柠口味", bounding_box=BoundingBox(left=24, top=108, width=84, height=22)),
            ],
        ),
    )


def _build_barcode_like_image() -> bytes:
    image = Image.new("RGB", (420, 520), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((290, 180, 404, 430), fill="black")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _build_plain_image() -> bytes:
    image = Image.new("RGB", (300, 200), "white")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


async def test_adaptive_block_ocr_provider_prefers_row_aware_candidate_for_barcode_like_region() -> None:
    base_provider = StubBaseBlockOcrProvider()
    provider = AdaptiveBlockOcrProvider(base_ocr_provider=base_provider)

    result = await provider.recognize(_build_context(_build_barcode_like_image()))

    assert [line.provider_name for line in result.lines] == [
        "adaptive-block-paddleocr",
        "adaptive-block-paddleocr",
        "adaptive-block-paddleocr",
    ]
    assert result.lines[0].text.startswith("品名：外星人电解质水低糖")
    assert result.lines[1].text == "6937003766315"
    assert result.lines[2].text.startswith("元气森林 出品 BQ-")
    summary = result.summary
    assert summary["selectedRoute"] == "row_aware_reflow"
    assert summary["candidateCount"] == 5
    assert set(summary["candidateScores"]) == {
        "original",
        "enhanced_full",
        "text_column_crop",
        "row_aware_reflow",
        "mineru_text_prior",
    }
    artifact = json.loads(result.artifact_json)
    assert artifact["selectedRoute"] == "row_aware_reflow"
    assert artifact["selectedArtifact"]["route"] == "row_aware_reflow"
    assert artifact["candidateTexts"]["mineru_text_prior"] == "外星人电解质水低糖电解质饮料青柠口味"
    assert artifact["selectorSignals"]["row_aware_reflow"]["mineruSimilarity"] > artifact["selectorSignals"]["original"]["mineruSimilarity"]
    assert artifact["barcodeDigitsCandidate"]["text"] == "6937003766315"
    assert artifact["bottomRightInfoCandidate"]["text"].startswith("元气森林 出品 BQ-")
    assert set(artifact["protectedZones"]) == {"barcode_digits_zone", "bottom_right_info_zone"}
    assert artifact["tailLossSignals"]["row_aware_reflow"]["lostBottomRightInfo"] is False


async def test_adaptive_block_ocr_provider_skips_barcode_variants_when_region_not_detected() -> None:
    base_provider = StubBaseBlockOcrProvider()
    provider = AdaptiveBlockOcrProvider(base_ocr_provider=base_provider)

    result = await provider.recognize(_build_context(_build_plain_image()))

    assert result.summary["candidateCount"] == 3
    assert result.summary["selectedRoute"] == "original"
    assert "mineru_text_prior" in result.summary["candidateScores"]
    assert all("row_aware_reflow" not in call for call in base_provider.calls)
    assert all("text_column_crop" not in call for call in base_provider.calls)
    assert all("barcode_digits_zone" not in call for call in base_provider.calls)
    assert all("bottom_right_info_zone" not in call for call in base_provider.calls)


class StubNoisyBaseBlockOcrProvider(StubBaseBlockOcrProvider):
    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        self.calls.append(context.filename)
        route_name = self._route_name(context.filename)
        line = RecognizedTextLine(
            text=f"110902000206-{route_name}",
            confidence=0.88,
            provider_name=self.provider_name,
            bounding_box=BoundingBox(left=10, top=10, width=120, height=24),
            polygon=((10, 10), (130, 10), (130, 34), (10, 34)),
        )
        return OcrProviderResult(
            lines=[line],
            artifact_json=json.dumps({"route": route_name, "text": line.text}, ensure_ascii=False),
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": line.confidence,
            },
        )


async def test_adaptive_block_ocr_provider_can_select_mineru_text_prior_when_ocr_candidates_are_noisy() -> None:
    base_provider = StubNoisyBaseBlockOcrProvider()
    provider = AdaptiveBlockOcrProvider(base_ocr_provider=base_provider)

    result = await provider.recognize(_build_context(_build_barcode_like_image(), mineru_text="配料：水、白砂糖、食用葡萄糖"))

    assert result.summary["selectedRoute"] == "mineru_text_prior"
    assert result.lines[0].text == "配料：水、白砂糖、食用葡萄糖"
    artifact = json.loads(result.artifact_json)
    assert artifact["selectedRoute"] == "mineru_text_prior"
    assert artifact["candidateTexts"]["mineru_text_prior"] == "配料：水、白砂糖、食用葡萄糖"
