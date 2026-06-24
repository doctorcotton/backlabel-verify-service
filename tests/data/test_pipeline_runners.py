from backlabel_verify_service.application.models import BlockCoordinateSpace, BlockImageRef, BlockSource, DocumentBlock, ParsedDocument, ParsedPage
from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedField, PipelineProfile
import backlabel_verify_service.data.pipeline_runners as pipeline_runners


class StubOcrProvider:
    provider_name = "stub-paddleocr"
    model_profile = "ppocrv5-server"

    def __init__(self, *, recognized_text: str = "饮用水，白砂唐") -> None:
        self.calls = 0
        self.recognized_text = recognized_text
        self.last_context: PipelineContext | None = None

    async def recognize(self, context: PipelineContext):
        self.calls += 1
        self.last_context = context
        recognized_text_line_cls = getattr(__import__("backlabel_verify_service.domain.models", fromlist=["RecognizedTextLine"]), "RecognizedTextLine")
        ocr_result_cls = getattr(__import__("backlabel_verify_service.domain.models", fromlist=["OcrProviderResult"]), "OcrProviderResult")
        return ocr_result_cls(
            lines=[
                recognized_text_line_cls(
                    text=self.recognized_text,
                    confidence=0.93,
                    provider_name=self.provider_name,
                    bounding_box=BoundingBox(left=11, top=22, width=77, height=18),
                    polygon=((11, 22), (88, 22), (88, 40), (11, 40)),
                )
            ],
            artifact_json=f'{{"rec_texts":["{self.recognized_text}"],"rec_scores":[0.93]}}',
            summary={
                "modelProfile": self.model_profile,
                "lineCount": 1,
                "avgConfidence": 0.93,
            },
        )


class StubBlockOcrProvider(StubOcrProvider):
    provider_name = "stub-block-ocr"
    model_profile = "block-ocr"


class StubAdaptiveBlockOcrProvider(StubBlockOcrProvider):
    async def recognize(self, context: PipelineContext):
        result = await super().recognize(context)
        recognized_text_line_cls = getattr(
            __import__("backlabel_verify_service.domain.models", fromlist=["RecognizedTextLine"]),
            "RecognizedTextLine",
        )
        result.lines.append(
            recognized_text_line_cls(
                text="6937003766315",
                confidence=0.99,
                provider_name=self.provider_name,
                bounding_box=BoundingBox(left=210, top=18, width=18, height=110),
                polygon=((210, 18), (228, 18), (228, 128), (210, 128)),
            )
        )
        result.summary.update(
            {
                "selectedRoute": "row_aware_reflow",
                "candidateScores": {
                    "original": {"total": 71.2},
                    "row_aware_reflow": {"total": 102.6},
                    "mineru_text_prior": {"total": 74.1},
                },
                "protectedZones": ["barcode_digits_zone", "bottom_right_info_zone"],
                "barcodeDigitsCandidate": {"text": "6937003766315", "confidence": 0.99},
                "bottomRightInfoCandidate": {"text": "元气森林 出品 BQ-WXRDJZS-DT600-QN-ZHA-6.0", "confidence": 0.96},
            }
        )
        result.artifact_json = '{"selectedRoute":"row_aware_reflow","candidateScores":{"row_aware_reflow":{"total":102.6}},"protectedZones":["barcode_digits_zone","bottom_right_info_zone"],"barcodeDigitsCandidate":{"text":"6937003766315"},"bottomRightInfoCandidate":{"text":"元气森林 出品 BQ-WXRDJZS-DT600-QN-ZHA-6.0"}}'
        return result


class StubTextPostProcessor:
    provider_name = "stub-llm"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def process(
        self,
        *,
        field_key: str,
        ocr_text: str,
        ocr_confidence: float,
        evidence_bbox: BoundingBox | None,
        context: PipelineContext,
        recognized_lines: list[object],
    ):
        self.calls.append(
            {
                "field_key": field_key,
                "ocr_text": ocr_text,
                "ocr_confidence": ocr_confidence,
                "recognized_line_count": len(recognized_lines),
            }
        )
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
            ),
            ExpectedField(
                field_key="barcode_digits",
                expected_text="6937003766315",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                review_confidence_threshold=0.99,
            ),
        ],
    )


class StubBlockCropper:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def crop(self, *, page_image: BlockImageRef, block: DocumentBlock):
        self.calls.append(block.block_id)
        cropped_cls = getattr(
            __import__("backlabel_verify_service.application.models", fromlist=["CroppedBlockImage"]),
            "CroppedBlockImage",
        )
        return cropped_cls(
            block_id=block.block_id,
            page_number=page_image.page_number,
            image_bytes=b"cropped-image",
            mime_type="image/png",
            offset_x=block.bounding_box.left,
            offset_y=block.bounding_box.top,
            scale=1.0,
            original_width=block.bounding_box.width,
            original_height=block.bounding_box.height,
        )


def _build_parsed_document(*, text: str, confidence: float | None, block_type: str = "text") -> ParsedDocument:
    return ParsedDocument(
        filename="label.pdf",
        content_type="application/pdf",
        parser_name="mineru-api-vlm",
        pages=[
            ParsedPage(
                page_number=1,
                width=640,
                height=480,
                image_ref=BlockImageRef(
                    page_number=1,
                    image_bytes=b"page-image",
                    mime_type="image/png",
                    width=640,
                    height=480,
                ),
            )
        ],
        blocks=[
            DocumentBlock(
                block_id="block_ingredients",
                page_number=1,
                bounding_box=BoundingBox(left=120, top=240, width=180, height=42),
                block_type=block_type,
                text=text,
                reading_order=1,
                source=BlockSource.MINERU,
                coordinate_space=BlockCoordinateSpace.PIXEL,
                confidence=None if confidence is None else getattr(
                    __import__("backlabel_verify_service.application.models", fromlist=["BlockConfidence"]),
                    "BlockConfidence",
                )(text=confidence),
            )
        ],
        raw_summary={"blockCount": 1, "pageCount": 1},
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


async def test_paddle_ocr_then_llm_runner_streams_field_progress_when_debug_enabled(capsys) -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrThenLlmRunner", None)
    assert runner_cls is not None

    runner = runner_cls(
        ocr_provider=StubOcrProvider(),
        text_post_processor=StubTextPostProcessor(),
    )
    context = _build_context()
    context.pipeline_profile = PipelineProfile.OCR_THEN_LLM
    context.debug = True

    await runner.run(context)

    captured = capsys.readouterr().out
    assert "[pipeline] OCR 开始" in captured
    assert "[pipeline] OCR 完成，共 1 个字段" in captured
    assert "[pipeline] [1/1] ingredients 开始" in captured
    assert "[pipeline] [1/1] ingredients 完成" in captured
    assert "[pipeline] 视觉后处理完成" in captured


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
    assert text_post_processor.calls == [
        {
            "field_key": "ingredients",
            "ocr_text": "饮用水，白砂唐",
            "ocr_confidence": 0.93,
            "recognized_line_count": 1,
        }
    ]
    assert result.extraction_items[0].text == "饮用水，白砂糖"
    assert result.extraction_items[0].ocr_raw_text == "饮用水，白砂唐"
    assert result.extraction_items[0].llm_corrected_text == "饮用水，白砂糖"


async def test_paddle_ocr_only_runner_prefers_high_confidence_mineru_block_text() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrOnlyRunner", None)
    assert runner_cls is not None

    ocr_provider = StubOcrProvider()
    cropper = StubBlockCropper()
    runner = runner_cls(ocr_provider=ocr_provider, block_cropper=cropper)

    context = _build_context()
    context.filename = "label.pdf"
    context.file_bytes = b"%PDF-1.7 fake"
    context.parsed_document = _build_parsed_document(text="饮用水，白砂糖", confidence=0.99)

    result = await runner.run(context)

    assert ocr_provider.calls == 0
    assert cropper.calls == []
    assert result.extraction_items[0].text == "饮用水，白砂糖"
    assert [artifact.stage_name for artifact in result.stage_artifacts] == [
        "block_plan",
        "extract",
        "canonical_extraction",
    ]


async def test_paddle_ocr_only_runner_falls_back_to_crop_ocr_for_low_confidence_blocks() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrOnlyRunner", None)
    assert runner_cls is not None

    ocr_provider = StubOcrProvider(recognized_text="整页 OCR 不该被调用")
    block_ocr_provider = StubBlockOcrProvider(recognized_text="饮用水，白砂糖")
    cropper = StubBlockCropper()
    runner = runner_cls(
        ocr_provider=ocr_provider,
        block_cropper=cropper,
        block_ocr_provider=block_ocr_provider,
    )

    context = _build_context()
    context.filename = "label.pdf"
    context.file_bytes = b"%PDF-1.7 fake"
    context.parsed_document = _build_parsed_document(text="饮用水，白砂唐", confidence=0.2)

    result = await runner.run(context)

    assert cropper.calls == ["block_ingredients"]
    assert ocr_provider.calls == 0
    assert block_ocr_provider.calls == 1
    assert block_ocr_provider.last_context is not None
    assert block_ocr_provider.last_context.file_bytes == b"cropped-image"
    assert block_ocr_provider.last_context.block_ocr_hint is not None
    assert block_ocr_provider.last_context.block_ocr_hint.block_id == "block_ingredients"
    assert block_ocr_provider.last_context.block_ocr_hint.fallback_reason == "low_text_confidence"
    assert block_ocr_provider.last_context.block_ocr_hint.mineru_text == "饮用水，白砂唐"
    assert block_ocr_provider.last_context.block_ocr_hint.reading_order == 1
    assert result.extraction_items[0].text == "饮用水，白砂糖"
    assert [artifact.stage_name for artifact in result.stage_artifacts] == [
        "block_plan",
        "block_crop",
        "extract",
        "canonical_extraction",
    ]


async def test_paddle_ocr_only_runner_falls_back_to_crop_ocr_for_table_blocks() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrOnlyRunner", None)
    assert runner_cls is not None

    ocr_provider = StubOcrProvider(recognized_text="整页 OCR 不该被调用")
    block_ocr_provider = StubBlockOcrProvider(recognized_text="营养成分表")
    cropper = StubBlockCropper()
    runner = runner_cls(
        ocr_provider=ocr_provider,
        block_cropper=cropper,
        block_ocr_provider=block_ocr_provider,
    )

    context = _build_context()
    context.filename = "label.pdf"
    context.file_bytes = b"%PDF-1.7 fake"
    context.parsed_document = _build_parsed_document(text="营养成分表", confidence=0.99, block_type="table")

    result = await runner.run(context)

    assert cropper.calls == ["block_ingredients"]
    assert ocr_provider.calls == 0
    assert block_ocr_provider.calls == 1
    assert result.extraction_items[0].text == "营养成分表"
    assert [artifact.stage_name for artifact in result.stage_artifacts] == [
        "block_plan",
        "block_crop",
        "extract",
        "canonical_extraction",
    ]


async def test_paddle_ocr_only_runner_exposes_block_route_debug_summary_in_extract_artifact() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrOnlyRunner", None)
    assert runner_cls is not None

    ocr_provider = StubOcrProvider(recognized_text="整页 OCR 不该被调用")
    block_ocr_provider = StubAdaptiveBlockOcrProvider(recognized_text="饮用水，白砂糖")
    cropper = StubBlockCropper()
    runner = runner_cls(
        ocr_provider=ocr_provider,
        block_cropper=cropper,
        block_ocr_provider=block_ocr_provider,
    )

    context = _build_context()
    context.filename = "label.pdf"
    context.file_bytes = b"%PDF-1.7 fake"
    context.parsed_document = _build_parsed_document(text="饮用水，白砂唐", confidence=0.2)

    result = await runner.run(context)

    extract_artifact = next(artifact for artifact in result.stage_artifacts if artifact.stage_name == "extract")
    assert '"selectedRoute": "row_aware_reflow"' in extract_artifact.content
    assert '"blockId": "block_ingredients"' in extract_artifact.content
    assert '"barcodeDigitsCandidate": {"text": "6937003766315"' in extract_artifact.content
    assert '"protectedZones": ["barcode_digits_zone", "bottom_right_info_zone"]' in extract_artifact.content


async def test_paddle_ocr_only_runner_emits_barcode_digits_as_independent_field() -> None:
    runner_cls = getattr(pipeline_runners, "PaddleOcrOnlyRunner", None)
    assert runner_cls is not None

    ocr_provider = StubOcrProvider(recognized_text="整页 OCR 不该被调用")
    block_ocr_provider = StubAdaptiveBlockOcrProvider(recognized_text="饮用水，白砂糖")
    cropper = StubBlockCropper()
    runner = runner_cls(
        ocr_provider=ocr_provider,
        block_cropper=cropper,
        block_ocr_provider=block_ocr_provider,
    )

    context = _build_context()
    context.filename = "label.pdf"
    context.file_bytes = b"%PDF-1.7 fake"
    context.parsed_document = _build_parsed_document(text="饮用水，白砂唐", confidence=0.2)

    result = await runner.run(context)

    extraction_map = {item.field_key: item for item in result.extraction_items}
    assert extraction_map["ingredients"].text == "饮用水，白砂糖"
    assert extraction_map["barcode_digits"].text == "6937003766315"
