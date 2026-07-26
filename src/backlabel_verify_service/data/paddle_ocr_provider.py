from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from backlabel_verify_service.application.pipeline_registry import PipelineContext
from backlabel_verify_service.domain.models import (
    BoundingBox,
    OcrProviderResult,
    RecognizedTextLine,
)


class PaddleOcrProviderError(RuntimeError):
    pass


class PaddleOcrProvider:
    # 惰性加载 PaddleOCR，避免服务启动时强依赖模型和推理引擎。
    def __init__(
        self,
        *,
        provider_name: str = "paddleocr-ppocrv5-server",
        model_profile: str = "ppocrv5-server",
        text_detection_model_name: str = "PP-OCRv5_server_det",
        text_recognition_model_name: str = "PP-OCRv5_server_rec",
        engine_factory: Callable[..., object] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model_profile = model_profile
        self._text_detection_model_name = text_detection_model_name
        self._text_recognition_model_name = text_recognition_model_name
        self._engine_factory = engine_factory or self._build_engine
        self._engine: object | None = None
        self._engine_lock = asyncio.Lock()

    async def recognize(self, context: PipelineContext) -> OcrProviderResult:
        engine = await self._get_engine()
        input_path = self._write_temp_input(context)
        artifact_path = self._create_temp_json_path()
        try:
            prediction = self._resolve_first_prediction(engine.predict(input=input_path))
            self._save_prediction_json(prediction, artifact_path)
            payload = self._load_payload(artifact_path)
            lines = self._build_lines(payload)
            return OcrProviderResult(
                lines=lines,
                artifact_json=json.dumps(payload, ensure_ascii=False),
                summary={
                    "modelProfile": self.model_profile,
                    "lineCount": len(lines),
                    "avgConfidence": round(mean([line.confidence for line in lines]), 2) if lines else 0.0,
                },
            )
        except PaddleOcrProviderError:
            raise
        except Exception as error:
            raise PaddleOcrProviderError(str(error)) from error
        finally:
            self._cleanup_temp_file(input_path)
            self._cleanup_temp_file(artifact_path)

    async def _get_engine(self) -> object:
        if self._engine is not None:
            return self._engine
        async with self._engine_lock:
            if self._engine is not None:
                return self._engine
            try:
                self._engine = self._engine_factory(
                    text_detection_model_name=self._text_detection_model_name,
                    text_recognition_model_name=self._text_recognition_model_name,
                )
            except Exception as error:
                raise PaddleOcrProviderError(str(error)) from error
            return self._engine

    def _build_engine(self, **kwargs: object) -> object:
        try:
            import paddle  # noqa: F401
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise PaddleOcrProviderError(
                "PaddleOCR 依赖未安装，请先执行 uv sync --extra paddle"
            ) from error
        return PaddleOCR(**kwargs)

    def _write_temp_input(self, context: PipelineContext) -> str:
        suffix = Path(context.filename).suffix or ".img"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(context.file_bytes)
            return temp_file.name

    def _create_temp_json_path(self) -> str:
        file_descriptor, artifact_path = tempfile.mkstemp(suffix=".json")
        os.close(file_descriptor)
        return artifact_path

    def _resolve_first_prediction(self, predictions: object) -> object:
        if isinstance(predictions, list):
            if not predictions:
                raise PaddleOcrProviderError("paddleocr returned no predictions")
            return predictions[0]
        iterator = iter(predictions)
        try:
            return next(iterator)
        except StopIteration as error:
            raise PaddleOcrProviderError("paddleocr returned no predictions") from error

    def _save_prediction_json(self, prediction: object, artifact_path: str) -> None:
        if hasattr(prediction, "save_to_json"):
            prediction.save_to_json(artifact_path)
            return
        if isinstance(prediction, dict):
            Path(artifact_path).write_text(json.dumps(prediction), encoding="utf-8")
            return
        raise PaddleOcrProviderError("unsupported paddleocr prediction payload")

    def _load_payload(self, artifact_path: str) -> dict[str, Any]:
        payload = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            if not payload:
                return {}
            payload = payload[0]
        if not isinstance(payload, dict):
            raise PaddleOcrProviderError("unsupported paddleocr artifact json")
        return payload

    def _build_lines(self, payload: dict[str, Any]) -> list[RecognizedTextLine]:
        texts = list(payload.get("rec_texts", []))
        scores = list(payload.get("rec_scores", []))
        polygons = list(payload.get("rec_polys", []))
        boxes = list(payload.get("rec_boxes", []))
        lines: list[RecognizedTextLine] = []

        for index, text in enumerate(texts):
            score = float(scores[index]) if index < len(scores) else 0.0
            polygon = self._normalize_polygon(polygons[index]) if index < len(polygons) else ()
            bounding_box = self._normalize_bounding_box(boxes[index] if index < len(boxes) else None, polygon)
            lines.append(
                RecognizedTextLine(
                    text=str(text),
                    confidence=score,
                    provider_name=self.provider_name,
                    bounding_box=bounding_box,
                    polygon=polygon,
                )
            )
        return lines

    def _normalize_polygon(self, raw_polygon: object) -> tuple[tuple[float, float], ...]:
        if not isinstance(raw_polygon, list):
            return ()
        return tuple((float(point[0]), float(point[1])) for point in raw_polygon)

    def _normalize_bounding_box(
        self,
        raw_box: object,
        polygon: tuple[tuple[float, float], ...],
    ) -> BoundingBox:
        if isinstance(raw_box, list) and len(raw_box) == 4:
            left, top, right, bottom = [float(value) for value in raw_box]
            return BoundingBox(
                left=left,
                top=top,
                width=max(0.0, right - left),
                height=max(0.0, bottom - top),
            )
        if polygon:
            xs = [point[0] for point in polygon]
            ys = [point[1] for point in polygon]
            left = min(xs)
            top = min(ys)
            return BoundingBox(
                left=left,
                top=top,
                width=max(xs) - left,
                height=max(ys) - top,
            )
        return BoundingBox(left=0.0, top=0.0, width=0.0, height=0.0)

    def _cleanup_temp_file(self, path: str) -> None:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass
