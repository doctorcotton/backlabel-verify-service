from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(slots=True, frozen=True)
class TaskLogEntry:
    ts: str
    task_id: str
    trace_id: str
    pipeline_profile: str
    stage_name: str
    event_name: str
    status: str
    chunk_id: str | None = None
    provider_name: str | None = None
    payload: dict[str, object] = field(default_factory=dict)


class JsonlTaskLogManager:
    # 任务级日志统一收口成 JSONL，便于按 task 回放整条 agent 执行链。
    def __init__(
        self,
        *,
        task_id: str,
        trace_id: str,
        pipeline_profile: str,
    ) -> None:
        self._task_id = task_id
        self._trace_id = trace_id
        self._pipeline_profile = pipeline_profile
        self._entries: list[TaskLogEntry] = []

    def record(
        self,
        *,
        stage_name: str,
        event_name: str,
        status: str,
        payload: dict[str, object] | None = None,
        chunk_id: str | None = None,
        provider_name: str | None = None,
    ) -> None:
        self._entries.append(
            TaskLogEntry(
                ts=datetime.now(tz=UTC).isoformat(),
                task_id=self._task_id,
                trace_id=self._trace_id,
                pipeline_profile=self._pipeline_profile,
                stage_name=stage_name,
                event_name=event_name,
                status=status,
                chunk_id=chunk_id,
                provider_name=provider_name,
                payload=dict(payload or {}),
            )
        )

    def build_artifact(self) -> bytes:
        rendered = "\n".join(
            json.dumps(
                {
                    "ts": entry.ts,
                    "task_id": entry.task_id,
                    "trace_id": entry.trace_id,
                    "pipeline_profile": entry.pipeline_profile,
                    "stage_name": entry.stage_name,
                    "event_name": entry.event_name,
                    "status": entry.status,
                    "chunk_id": entry.chunk_id,
                    "provider_name": entry.provider_name,
                    "payload": entry.payload,
                },
                ensure_ascii=False,
            )
            for entry in self._entries
        )
        return rendered.encode("utf-8")


class JsonlTaskLogManagerFactory:
    def create(
        self,
        *,
        task_id: str,
        trace_id: str,
        pipeline_profile: str,
    ) -> JsonlTaskLogManager:
        return JsonlTaskLogManager(
            task_id=task_id,
            trace_id=trace_id,
            pipeline_profile=pipeline_profile,
        )
