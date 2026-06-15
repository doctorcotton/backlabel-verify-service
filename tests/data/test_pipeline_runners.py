from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedField, PipelineProfile
import backlabel_verify_service.data.pipeline_runners as pipeline_runners


class StubOcrProvider:
    provider_name = "stub-paddleocr"
    model_profile = "ppocrv5-server"

    def __init__(self) -> None:
        self.calls = 0

    async def recognize(self, context: PipelineContext):
        self.calls += 1
        recognized_text_line_cls = getattr(__import__("backlabel_verify_service.domain.models", fromlist=["RecognizedTextLine"]), "RecognizedTextLine")
        ocr_result_cls = getattr(__import__("backlabel_verify_service.domain.models", fromlist=["OcrProviderResult"]), "OcrProviderResult")
        return ocr_result_cls(
            lines=[
                recognized_text_line_cls(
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
    provider_name = "stub-llm"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def process(self, *, field_key: str, ocr_text: str, context: PipelineContext):
        self.calls.append((field_key, ocr_text))
        result_cls = getattr(__import__("backlabel_verify_service.domain.models", fromlist=["TextPostProcessResult"]), "TextPostProcessResult")
        return result_cls(
            text=ocr_text.replace("唐", "糖"),
            confidence=0.98,
            provider_name=self.provider_name,
        )


def _build_context() -> PipelineContext:
    return PipelineContext(
        task_id="task_123",
        trace_id="trace_123",
        filename="label.png",
        file_bytes=b"fake-image",
        document_id="doc-pass",
        template_id=None,
        debug=True,
        pipeline_profile=PipelineProfile.OCR_ONLY,
        expected_fields=[
            ExpectedField(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.6,
            )
        ],
    )


async def test_paddle_ocr_only_runner_projects_lines_and_emits_raw_ocr_artifact() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrOnlyRunner", None)

    assert runner_cls is not None

    ocr_provider = StubOcrProvider()
    runner = runner_cls(ocr_provider=ocr_provider)

    result = await runner.run(_build_context())

    assert ocr_provider.calls == 1
    assert result.extraction_items[0].ocr_raw_text == "饮用水，白砂唐"
    assert result.extraction_items[0].evidence_bbox == BoundingBox(left=11, top=22, width=77, height=18)
    assert [artifact.stage_name for artifact in result.stage_artifacts] == [
        "rasterize",
        "roi_detect",
        "extract",
        "canonical_extraction",
    ]
    assert result.stage_artifacts[2].summary == {
        "modelProfile": "ppocrv5-server",
        "lineCount": 1,
        "avgConfidence": 0.93,
    }


async def test_paddle_ocr_then_llm_runner_reuses_single_ocr_call() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrThenLlmRunner", None)

    assert runner_cls is not None

    ocr_provider = StubOcrProvider()
    text_post_processor = StubTextPostProcessor()
    runner = runner_cls(
        ocr_provider=ocr_provider,
        text_post_processor=text_post_processor,
    )

    context = _build_context()
    context.pipeline_profile = PipelineProfile.OCR_THEN_LLM

    result = await runner.run(context)

    assert ocr_provider.calls == 1
    assert text_post_processor.calls == [("ingredients", "饮用水，白砂唐")]
    assert result.extraction_items[0].text == "饮用水，白砂糖"
    assert result.extraction_items[0].ocr_raw_text == "饮用水，白砂唐"
    assert result.extraction_items[0].llm_corrected_text == "饮用水，白砂糖"
