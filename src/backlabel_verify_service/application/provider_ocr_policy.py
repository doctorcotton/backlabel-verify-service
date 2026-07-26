from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ProviderOcrPayload:
    text: str
    confidence: float
    rationale: str


def parse_provider_ocr_output(payload_text: str) -> ProviderOcrPayload:
    """字段与块 OCR 共用同一份输出合同和质量校验。"""

    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"provider OCR 输出不是合法 JSON: {error}") from error
    if not isinstance(payload, dict) or "text" not in payload or "confidence" not in payload:
        raise RuntimeError("provider OCR 输出缺少必填字段")
    text = payload["text"]
    confidence = payload["confidence"]
    rationale = payload.get("rationale", "")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("provider OCR 输出文字为空")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise RuntimeError("provider OCR confidence 非法")
    resolved_confidence = float(confidence)
    if not 0 <= resolved_confidence <= 1:
        raise RuntimeError("provider OCR confidence 超出 0 到 1")
    if not isinstance(rationale, str):
        raise RuntimeError("provider OCR rationale 非法")
    return ProviderOcrPayload(text=text, confidence=resolved_confidence, rationale=rationale)
