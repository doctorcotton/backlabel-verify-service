from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class FormatEvaluationMetrics:
    transcription_accuracy: float
    layout_preservation: float
    evidence_stability: float
    provider_compatibility: float
    conversion_stability: float
    runtime_cost: float

    @property
    def total_score(self) -> float:
        return (
            self.transcription_accuracy
            + self.layout_preservation
            + self.evidence_stability
            + self.provider_compatibility
            + self.conversion_stability
            + self.runtime_cost
        )


@dataclass(slots=True, frozen=True)
class FormatEvaluationScorecard:
    format_name: str
    metrics: FormatEvaluationMetrics
    operational_complexity: int


@dataclass(slots=True, frozen=True)
class CanonicalFormatDecision:
    selected_format: str
    tie_break_reason: str
    scorecards: list[FormatEvaluationScorecard] = field(default_factory=list)


def select_canonical_format(scorecards: list[FormatEvaluationScorecard]) -> CanonicalFormatDecision:
    if not scorecards:
        raise ValueError("scorecards must not be empty")
    ranked = sorted(
        scorecards,
        key=lambda item: (
            item.metrics.total_score,
            item.metrics.evidence_stability,
            -item.operational_complexity,
        ),
        reverse=True,
    )
    selected = ranked[0]
    if len(ranked) == 1:
        return CanonicalFormatDecision(
            selected_format=selected.format_name,
            tie_break_reason="highest_total_score",
            scorecards=ranked,
        )
    next_item = ranked[1]
    if selected.metrics.total_score != next_item.metrics.total_score:
        tie_break_reason = "highest_total_score"
    elif selected.metrics.evidence_stability != next_item.metrics.evidence_stability:
        tie_break_reason = "evidence_stability"
    else:
        tie_break_reason = "operational_complexity"
    return CanonicalFormatDecision(
        selected_format=selected.format_name,
        tie_break_reason=tie_break_reason,
        scorecards=ranked,
    )
