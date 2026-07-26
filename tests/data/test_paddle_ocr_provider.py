import importlib

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import (
    ComparisonRule,
    ExpectedField,
    PipelineProfile,
)


class FakePrediction:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def save_to_json(self, save_path: str) -> None:
        import json
        from pathlib import Path

        Path(save_path).write_text(json.dumps(self._payload), encoding="utf-8")


class FakeEngine:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.predict_calls: list[str] = []

    def predict(self, input: str):
        self.predict_calls.append(input)
        return [FakePrediction(self.payload)]


def _build_context() -> PipelineContext:
    return PipelineContext(
        task_id="task_provider",
        trace_id="trace_provider",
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


async def test_paddle_ocr_provider_normalizes_saved_json_result() -> None:
    spec = importlib.util.find_spec("backlabel_verify_service.data.paddle_ocr_provider")
    assert spec is not None

    module = importlib.import_module("backlabel_verify_service.data.paddle_ocr_provider")
    provider_cls = getattr(module, "PaddleOcrProvider", None)

    assert provider_cls is not None

    fake_engine = FakeEngine(
        {
            "rec_texts": ["净含量 500ml", "饮用水，白砂唐"],
            "rec_scores": [0.61, 0.93],
            "rec_polys": [
                [[1, 2], [21, 2], [21, 10], [1, 10]],
                [[11, 22], [88, 22], [88, 40], [11, 40]],
            ],
            "rec_boxes": [[1, 2, 21, 10], [11, 22, 88, 40]],
        }
    )
    provider = provider_cls(
        provider_name="paddleocr-ppocrv5-server",
        model_profile="ppocrv5-server",
        engine_factory=lambda **_: fake_engine,
    )

    result = await provider.recognize(_build_context())

    assert fake_engine.predict_calls
    assert [line.text for line in result.lines] == ["净含量 500ml", "饮用水，白砂唐"]
    assert result.lines[1].bounding_box.left == 11
    assert result.summary == {
        "modelProfile": "ppocrv5-server",
        "lineCount": 2,
        "avgConfidence": 0.77,
    }


async def test_paddle_ocr_provider_raises_structured_error_when_engine_init_fails() -> None:
    spec = importlib.util.find_spec("backlabel_verify_service.data.paddle_ocr_provider")
    assert spec is not None

    module = importlib.import_module("backlabel_verify_service.data.paddle_ocr_provider")
    provider_cls = getattr(module, "PaddleOcrProvider", None)
    error_cls = getattr(module, "PaddleOcrProviderError", None)

    assert provider_cls is not None
    assert error_cls is not None

    provider = provider_cls(
        provider_name="paddleocr-ppocrv5-server",
        model_profile="ppocrv5-server",
        engine_factory=lambda **_: (_ for _ in ()).throw(RuntimeError("engine init failed")),
    )

    try:
        await provider.recognize(_build_context())
    except Exception as error:
        assert isinstance(error, error_cls)
        assert str(error) == "engine init failed"
    else:
        raise AssertionError("expected provider to raise PaddleOcrProviderError")
