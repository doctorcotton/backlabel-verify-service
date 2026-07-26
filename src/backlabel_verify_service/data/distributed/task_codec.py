from __future__ import annotations

from pydantic import TypeAdapter

from backlabel_verify_service.application.models import VerificationTask

_TASK_ADAPTER = TypeAdapter(VerificationTask)


def serialize_task(task: VerificationTask) -> dict[str, object]:
    payload = _TASK_ADAPTER.dump_python(task, mode="json")
    if not isinstance(payload, dict):
        raise RuntimeError("VerificationTask 序列化结果不是对象")
    return payload


def deserialize_task(payload: dict[str, object]) -> VerificationTask:
    return _TASK_ADAPTER.validate_python(payload)
