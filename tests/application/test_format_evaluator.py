from backlabel_verify_service.application.format_evaluator import (
    FormatEvaluationMetrics,
    FormatEvaluationScorecard,
    select_canonical_format,
)


def test_select_canonical_format_prefers_highest_total_score() -> None:
    winner = select_canonical_format(
        [
            FormatEvaluationScorecard(
                format_name="svg",
                metrics=FormatEvaluationMetrics(
                    transcription_accuracy=0.94,
                    layout_preservation=0.95,
                    evidence_stability=0.92,
                    provider_compatibility=0.88,
                    conversion_stability=0.96,
                    runtime_cost=0.84,
                ),
                operational_complexity=2,
            ),
            FormatEvaluationScorecard(
                format_name="png",
                metrics=FormatEvaluationMetrics(
                    transcription_accuracy=0.90,
                    layout_preservation=0.84,
                    evidence_stability=0.86,
                    provider_compatibility=0.95,
                    conversion_stability=0.98,
                    runtime_cost=0.90,
                ),
                operational_complexity=1,
            ),
        ]
    )

    assert winner.selected_format == "svg"
    assert winner.tie_break_reason == "highest_total_score"


def test_select_canonical_format_uses_evidence_then_complexity_as_tiebreaker() -> None:
    winner = select_canonical_format(
        [
            FormatEvaluationScorecard(
                format_name="pdf",
                metrics=FormatEvaluationMetrics(
                    transcription_accuracy=0.90,
                    layout_preservation=0.90,
                    evidence_stability=0.91,
                    provider_compatibility=0.90,
                    conversion_stability=0.89,
                    runtime_cost=0.90,
                ),
                operational_complexity=3,
            ),
            FormatEvaluationScorecard(
                format_name="png",
                metrics=FormatEvaluationMetrics(
                    transcription_accuracy=0.90,
                    layout_preservation=0.90,
                    evidence_stability=0.93,
                    provider_compatibility=0.90,
                    conversion_stability=0.87,
                    runtime_cost=0.90,
                ),
                operational_complexity=1,
            ),
        ]
    )

    assert winner.selected_format == "png"
    assert winner.tie_break_reason == "evidence_stability"
