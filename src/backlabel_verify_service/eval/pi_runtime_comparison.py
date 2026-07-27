from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any


@dataclass(slots=True, frozen=True)
class PiRuntimePromotionDecision:
    passed: bool
    checks: dict[str, bool]
    comparison: dict[str, float | int]

    def as_artifact(self) -> dict[str, object]:
        return {
            "artifactType": "pi_runtime_comparison",
            "version": "v1",
            "passed": self.passed,
            "checks": self.checks,
            "comparison": self.comparison,
        }


def compare_runtime_reports(
    *,
    baseline: dict[str, Any],
    pi_report: dict[str, Any],
) -> PiRuntimePromotionDecision:
    baseline_results = _results(baseline)
    pi_results = _results(pi_report)
    baseline_summary = _summary(baseline)
    pi_summary = _summary(pi_report)
    sample_count = int(pi_summary.get("sampleCount", len(pi_results)))
    baseline_accuracy = _accuracy(baseline_summary, baseline_results)
    pi_accuracy = _accuracy(pi_summary, pi_results)
    baseline_p95_latency = _p95(
        [float(item.get("elapsedMs", 0.0)) for item in baseline_results]
    )
    pi_p95_latency = _p95(
        [float(item.get("elapsedMs", 0.0)) for item in pi_results]
    )
    baseline_p95_calls = _p95(
        [float(item.get("gatewayCallCount", 0.0)) for item in baseline_results]
    )
    pi_p95_calls = _p95(
        [float(item.get("gatewayCallCount", 0.0)) for item in pi_results]
    )
    task_failures = int(pi_summary.get("taskFailureCount", 0))
    aborted = int(pi_summary.get("abortedCount", 0))
    false_passes = int(pi_summary.get("falsePassCount", 0))
    evidence_complete = int(
        pi_summary.get(
            "evidenceCompleteCount",
            sum(bool(item.get("evidenceComplete")) for item in pi_results),
        )
    )
    duplicate_provider_calls = int(
        pi_summary.get("duplicateProviderCallCount", 0)
    )
    checks = {
        "task_failure_zero": task_failures == 0,
        "aborted_zero": aborted == 0,
        "false_pass_zero": false_passes == 0,
        "accuracy_not_lower": pi_accuracy >= baseline_accuracy,
        "evidence_complete": evidence_complete == sample_count,
        "p95_latency_within_1_5x": (
            baseline_p95_latency <= 0
            or pi_p95_latency <= baseline_p95_latency * 1.5
        ),
        "p95_gateway_calls_within_2x": (
            baseline_p95_calls <= 0
            or pi_p95_calls <= baseline_p95_calls * 2
        ),
        "duplicate_provider_calls_zero": duplicate_provider_calls == 0,
    }
    return PiRuntimePromotionDecision(
        passed=all(checks.values()),
        checks=checks,
        comparison={
            "sampleCount": sample_count,
            "taskFailureCount": task_failures,
            "abortedCount": aborted,
            "falsePassCount": false_passes,
            "baselineAccuracy": baseline_accuracy,
            "piAccuracy": pi_accuracy,
            "baselineP95LatencyMs": baseline_p95_latency,
            "piP95LatencyMs": pi_p95_latency,
            "baselineP95GatewayCalls": baseline_p95_calls,
            "piP95GatewayCalls": pi_p95_calls,
            "evidenceCompleteCount": evidence_complete,
            "duplicateProviderCallCount": duplicate_provider_calls,
        },
    )


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    value = report.get("summary", {})
    return value if isinstance(value, dict) else {}


def _results(report: dict[str, Any]) -> list[dict[str, Any]]:
    value = report.get("results", [])
    return [item for item in value if isinstance(item, dict)]


def _accuracy(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> float:
    for name in ("fieldVerbatimAccuracy", "verbatim_recognition_accuracy"):
        value = summary.get(name)
        if isinstance(value, (int, float)):
            return float(value)
    if not results:
        return 0.0
    return sum(bool(item.get("recognizedOk")) for item in results) / len(
        results
    )


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, ceil(len(ordered) * 0.95) - 1)
    return ordered[index]
