from __future__ import annotations

import os
import json


def _read_env(name: str) -> str:
    return os.getenv(name, "").strip()


def read_positive_float(name: str, default: float) -> float:
    raw = _read_env(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def read_positive_int(name: str, default: int) -> int:
    raw = _read_env(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def agent_detect_max_side() -> float:
    return read_positive_float("AGENT_DETECT_MAX_SIDE", 2400.0)


def agent_ocr_crop_max_side() -> float:
    return read_positive_float("AGENT_OCR_CROP_MAX_SIDE", 2048.0)


def agent_locator_image_detail() -> str:
    detail = _read_env("AGENT_LOCATOR_IMAGE_DETAIL") or "high"
    return detail


def agent_max_locate_attempts() -> int:
    return read_positive_int("AGENT_MAX_LOCATE_ATTEMPTS", 2)


def agent_max_locate_candidates() -> int:
    return read_positive_int("AGENT_MAX_LOCATE_CANDIDATES", 3)


def agent_max_ocr_candidates() -> int:
    return read_positive_int("AGENT_MAX_OCR_CANDIDATES", 3)


def agent_ocr_max_output_tokens() -> int | None:
    raw = _read_env("AGENT_OCR_MAX_OUTPUT_TOKENS")
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def agent_region_detect_cache_dir() -> str:
    return _read_env("AGENT_REGION_DETECT_CACHE_DIR")


def agent_ocr_cache_dir() -> str:
    return _read_env("AGENT_OCR_CACHE_DIR")


def agent_enable_pixel_audit() -> bool:
    configured = (_read_env("AGENT_ENABLE_PIXEL_AUDIT") or "1").lower()
    return configured in {"1", "true", "yes", "on"}


def agent_logprob_margin_threshold() -> float:
    return read_positive_float("AGENT_LOGPROB_MARGIN_THRESHOLD", 0.2)


def agent_audit_confusion_sets() -> list[str]:
    raw_value = _read_env("AGENT_AUDIT_CONFUSION_SETS")
    if not raw_value:
        return ["0O", "o0", "1Il", "5S", "2Z", "8B", "己已巳", "未末", "口囗", "，,", "：:", "；;", "（）()"]
    if raw_value.startswith("["):
        try:
            payload = json.loads(raw_value)
        except json.JSONDecodeError:
            return []
        return [str(value) for value in payload if isinstance(value, str) and value]
    separator = ";" if ";" in raw_value else ","
    values = [value.strip() for value in raw_value.split(separator)]
    return [value for value in values if value]


def agent_pixel_refine_padding_px() -> int:
    return read_positive_int("AGENT_PIXEL_REFINE_PADDING_PX", 16)


def agent_pixel_refine_max_calls_per_field() -> int:
    return read_positive_int("AGENT_PIXEL_REFINE_MAX_CALLS_PER_FIELD", 6)


_LONG_TEXT_FIELD_KEYS = frozenset({"ingredients", "promo_copy", "standard_and_storage"})


def resolve_ocr_image_detail(field_key: str | None = None) -> str:
    detail = _read_env("AGENT_OCR_IMAGE_DETAIL") or "original"
    if detail != "auto":
        return detail
    if field_key in _LONG_TEXT_FIELD_KEYS:
        return "original"
    return "low"


def eval_benchmark_concurrency() -> int:
    return read_positive_int("EVAL_BENCHMARK_CONCURRENCY", 1)


def backlabel_max_concurrent_tasks() -> int:
    return read_positive_int("BACKLABEL_MAX_CONCURRENT_TASKS", 2)


def backlabel_max_pending_tasks() -> int:
    return read_positive_int("BACKLABEL_MAX_PENDING_TASKS", 16)


def backlabel_max_upload_bytes() -> int:
    return read_positive_int("BACKLABEL_MAX_UPLOAD_BYTES", 104_857_600)


def backlabel_layout_evidence_max_bytes() -> int:
    return read_positive_int("BACKLABEL_LAYOUT_EVIDENCE_MAX_BYTES", 16_777_216)
