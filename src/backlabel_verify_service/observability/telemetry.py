from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import inf


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    rendered = ",".join(f'{key}="{_escape_label(value)}"' for key, value in labels)
    return f"{{{rendered}}}"


@dataclass(slots=True)
class _HistogramPoint:
    bucket_counts: list[int]
    count: int = 0
    total: float = 0.0


class _PrometheusRegistry:
    def __init__(self) -> None:
        self._counters: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)
        self._gauges: dict[str, dict[tuple[tuple[str, str], ...], float]] = defaultdict(dict)
        self._histograms: dict[str, dict[str, object]] = {}

    def inc_counter(self, name: str, labels: dict[str, str], amount: float = 1.0) -> None:
        label_key = tuple(labels.items())
        existing = self._counters[name].get(label_key, 0.0)
        self._counters[name][label_key] = existing + amount

    def set_gauge(self, name: str, labels: dict[str, str], value: float) -> None:
        self._gauges[name][tuple(labels.items())] = value

    def observe_histogram(
        self,
        name: str,
        labels: dict[str, str],
        value: float,
        *,
        buckets: list[float],
        help_text: str,
    ) -> None:
        if name not in self._histograms:
            self._histograms[name] = {
                "help": help_text,
                "buckets": list(buckets),
                "points": {},
            }
        histogram = self._histograms[name]
        label_key = tuple(labels.items())
        points = histogram["points"]
        point = points.get(label_key)
        if point is None:
            point = _HistogramPoint(bucket_counts=[0 for _ in histogram["buckets"]])
            points[label_key] = point
        point.count += 1
        point.total += value
        for index, bucket in enumerate(histogram["buckets"]):
            if value <= bucket:
                point.bucket_counts[index] += 1
                break

    def render(self) -> str:
        lines: list[str] = []

        for name in sorted(self._counters):
            lines.append(f"# HELP {name} {name}")
            lines.append(f"# TYPE {name} counter")
            for labels, value in sorted(self._counters[name].items()):
                lines.append(f"{name}{_format_labels(labels)} {value:.1f}")

        for name in sorted(self._gauges):
            lines.append(f"# HELP {name} {name}")
            lines.append(f"# TYPE {name} gauge")
            for labels, value in sorted(self._gauges[name].items()):
                lines.append(f"{name}{_format_labels(labels)} {value:.1f}")

        for name in sorted(self._histograms):
            histogram = self._histograms[name]
            buckets: list[float] = histogram["buckets"]
            points: dict[tuple[tuple[str, str], ...], _HistogramPoint] = histogram["points"]
            lines.append(f"# HELP {name} {histogram['help']}")
            lines.append(f"# TYPE {name} histogram")
            for labels, point in sorted(points.items()):
                cumulative = 0
                for index, bucket in enumerate(buckets):
                    cumulative += point.bucket_counts[index]
                    bucket_labels = dict(labels)
                    bucket_labels["le"] = "+Inf" if bucket is inf else f"{bucket:g}"
                    lines.append(f"{name}_bucket{_format_labels(tuple(bucket_labels.items()))} {cumulative}")
                lines.append(f"{name}_count{_format_labels(labels)} {float(point.count):.1f}")
                lines.append(f"{name}_sum{_format_labels(labels)} {point.total:.6f}")

        return "\n".join(lines) + "\n"


class InMemoryTelemetryRecorder:
    # 这里同时保留事件快照和 Prometheus 文本导出，便于单测断言和后续替换。
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []
        self.provider_stage_metrics: list[dict[str, object]] = []
        self.provider_token_usage: list[dict[str, object]] = []
        self.artifact_metrics: list[dict[str, object]] = []
        self._registry = _PrometheusRegistry()
        self._duration_buckets = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, inf]

    def record_event(self, name: str, **payload: object) -> None:
        self.events.append({"name": name, **payload})

    def record_pi_runtime_event(
        self,
        *,
        event_name: str,
        status: str,
        capability: str = "",
        implementation_id: str = "",
        duration_ms: float | None = None,
        cache_hit: bool | None = None,
        value: float | None = None,
    ) -> None:
        labels = {
            "event": event_name,
            "status": status,
        }
        self._registry.inc_counter("backlabel_pi_runtime_events_total", labels)
        if capability:
            tool_labels = {
                "capability": capability,
                "implementation_id": implementation_id,
                "status": status,
                "cache_hit": str(bool(cache_hit)).lower(),
            }
            self._registry.inc_counter(
                "backlabel_pi_tool_calls_total",
                tool_labels,
            )
            if duration_ms is not None:
                self._registry.observe_histogram(
                    "backlabel_pi_tool_duration_ms",
                    tool_labels,
                    duration_ms,
                    buckets=self._duration_buckets,
                    help_text="Pi tool duration in milliseconds.",
                )
        if event_name == "model_turn_lease_wait" and value is not None:
            self._registry.observe_histogram(
                "backlabel_pi_provider_lease_wait_ms",
                {"status": status},
                value,
                buckets=self._duration_buckets,
                help_text="Pi model turn provider lease wait in milliseconds.",
            )
        if event_name == "model_tokens" and value is not None:
            self._registry.inc_counter(
                "backlabel_pi_model_tokens_total",
                {"status": status},
                value,
            )

    def record_task_queued(self, *, pipeline_profile: str, status: str) -> None:
        self._registry.inc_counter(
            "backlabel_verify_task_queue_total",
            {
                "pipeline_profile": pipeline_profile,
                "status": status,
            },
        )

    def record_task_queue_state(
        self,
        *,
        pipeline_profile: str,
        queue_depth: int,
        rejected_count: int,
    ) -> None:
        labels = {"pipeline_profile": pipeline_profile}
        self._registry.set_gauge("backlabel_verify_task_queue_depth", labels, float(queue_depth))
        self._registry.set_gauge("backlabel_verify_task_queue_rejected", labels, float(rejected_count))

    def record_task_finished(self, *, pipeline_profile: str, status: str, total_duration_ms: float) -> None:
        labels = {
            "pipeline_profile": pipeline_profile,
            "status": status,
        }
        self._registry.inc_counter("backlabel_verify_tasks_total", labels)
        self._registry.observe_histogram(
            "backlabel_verify_task_duration_ms",
            labels,
            total_duration_ms,
            buckets=self._duration_buckets,
            help_text="Task duration in milliseconds.",
        )

    def record_provider_stage(
        self,
        *,
        trace_id: str,
        task_id: str,
        pipeline_profile: str,
        provider_name: str,
        stage_name: str,
        status: str,
        duration_ms: float,
        block_id: str | None = None,
        round_index: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        payload = {
            "trace_id": trace_id,
            "task_id": task_id,
            "pipeline_profile": pipeline_profile,
            "provider_name": provider_name,
            "stage_name": stage_name,
            "status": status,
            "duration_ms": duration_ms,
            "block_id": block_id,
            "round_index": round_index,
        }
        self.provider_stage_metrics.append(payload)
        if prompt_tokens is not None or completion_tokens is not None:
            token_payload = {
                **payload,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            self.provider_token_usage.append(token_payload)
        self._registry.observe_histogram(
            "backlabel_verify_provider_duration_ms",
            {
                "pipeline_profile": pipeline_profile,
                "provider_name": provider_name,
                "stage_name": stage_name,
                "status": status,
            },
            duration_ms,
            buckets=self._duration_buckets,
            help_text="Provider stage duration in milliseconds.",
        )

    def record_artifact_stored(
        self,
        *,
        trace_id: str,
        task_id: str,
        pipeline_profile: str,
        provider_name: str,
        stage_name: str,
        content_type: str,
        content_length: int,
    ) -> None:
        payload = {
            "trace_id": trace_id,
            "task_id": task_id,
            "pipeline_profile": pipeline_profile,
            "provider_name": provider_name,
            "stage_name": stage_name,
            "content_type": content_type,
            "content_length": content_length,
        }
        self.artifact_metrics.append(payload)
        self._registry.inc_counter(
            "backlabel_verify_artifact_writes_total",
            {
                "pipeline_profile": pipeline_profile,
                "provider_name": provider_name,
                "stage_name": stage_name,
                "content_type": content_type,
            },
        )

    def render_metrics(self) -> str:
        return self._registry.render()
