from backlabel_verify_service.eval.pi_runtime_comparison import (
    compare_runtime_reports,
)


def test_pi_runtime_comparison_enforces_all_promotion_gates() -> None:
    baseline = {
        "summary": {
            "sampleCount": 2,
            "fieldVerbatimAccuracy": 0.9,
        },
        "results": [
            {"elapsedMs": 100, "gatewayCallCount": 2},
            {"elapsedMs": 200, "gatewayCallCount": 3},
        ],
    }
    pi_report = {
        "summary": {
            "sampleCount": 2,
            "taskFailureCount": 0,
            "abortedCount": 0,
            "falsePassCount": 0,
            "fieldVerbatimAccuracy": 0.95,
            "evidenceCompleteCount": 2,
            "duplicateProviderCallCount": 0,
        },
        "results": [
            {
                "elapsedMs": 180,
                "gatewayCallCount": 4,
                "evidenceComplete": True,
            },
            {
                "elapsedMs": 250,
                "gatewayCallCount": 5,
                "evidenceComplete": True,
            },
        ],
    }

    decision = compare_runtime_reports(
        baseline=baseline,
        pi_report=pi_report,
    )

    assert decision.passed is True
    assert decision.as_artifact()["artifactType"] == "pi_runtime_comparison"


def test_pi_runtime_comparison_blocks_false_pass() -> None:
    decision = compare_runtime_reports(
        baseline={"summary": {"sampleCount": 1}},
        pi_report={
            "summary": {
                "sampleCount": 1,
                "falsePassCount": 1,
                "evidenceCompleteCount": 1,
            }
        },
    )

    assert decision.passed is False
    assert decision.checks["false_pass_zero"] is False
