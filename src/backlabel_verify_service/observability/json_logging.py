from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

_SAFE_EXTRA_FIELDS = {
    "task_id",
    "trace_id",
    "traceparent",
    "stage_name",
    "provider_name",
    "duration_ms",
    "retry_count",
    "lease_owner",
    "error_code",
    "status",
    "model",
    "endpoint",
    "request_id",
    "output_length",
    "output_sha256",
    "worker_id",
}


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in _SAFE_EXTRA_FIELDS:
            value = getattr(record, name, None)
            if value is not None:
                payload[name] = value
        if record.exc_info is not None:
            payload["exceptionType"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_json_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
