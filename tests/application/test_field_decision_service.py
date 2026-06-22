import pytest

from backlabel_verify_service.application.field_decision_service import FieldDecisionService
from backlabel_verify_service.application.models import (
    AgentFieldPlan,
    CandidateOcrMatrix,
    LosslessCropResult,
    ProviderRegionOcrResult,
    RefereeDecision,
    RegionCandidate,
)
from backlabel_verify_service.domain.models import BoundingBox, ComparisonRule, ExpectedField, VerificationStatus


def _candidate(candidate_id: str = "cand-1") -> RegionCandidate:
    return RegionCandidate(
        candidate_id=candidate_id,
        bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
        score=0.9,
        rationale="center label",
    )


def _crop(candidate_id: str = "cand-1") -> LosslessCropResult:
    return LosslessCropResult(
        candidate_id=candidate_id,
        image_bytes=b"crop",
        image_mime_type="image/png",
        width=120,
        height=40,
        bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.1),
    )


def _matrix(
    *,
    candidate_id: str = "cand-1",
    provider_results: list[ProviderRegionOcrResult],
) -> CandidateOcrMatrix:
    return CandidateOcrMatrix(
        candidate=_candidate(candidate_id),
        crop=_crop(candidate_id),
        provider_results=provider_results,
    )


def _provider(name: str, text: str, confidence: float = 0.95) -> ProviderRegionOcrResult:
    return ProviderRegionOcrResult(
        provider_name=name,
        text=text,
        confidence=confidence,
        rationale="ocr",
        normalized_text=text.replace(" ", "").lower(),
    )


def _expected_field(*, expected_text: str = "净含量：600mL", threshold: float = 0.8) -> ExpectedField:
    return ExpectedField(
        field_key="net_content",
        expected_text=expected_text,
        comparison_rule=ComparisonRule.EXACT_MATCH,
        review_confidence_threshold=threshold,
    )


class _StubRefereeGateway:
    def __init__(self, decision: RefereeDecision) -> None:
        self._decision = decision
        self.calls: list[dict[str, object]] = []

    async def decide(self, **kwargs) -> RefereeDecision:
        self.calls.append(kwargs)
        return self._decision


@pytest.fixture
def field_plan() -> AgentFieldPlan:
    return AgentFieldPlan(field_key="net_content")


async def test_field_decision_returns_review_when_all_providers_empty(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        expected_field=_expected_field(),
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "", 0.0),
                    _provider("vllm_b", "  ", 0.0),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.status == VerificationStatus.REVIEW
    assert outcome.decision_reason == "agent_no_usable_provider_text"
    assert outcome.actual_text == ""


async def test_field_decision_passes_when_providers_agree(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        expected_field=_expected_field(),
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：600mL"),
                    _provider("vllm_b", "净含量：600mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.status == VerificationStatus.PASS
    assert outcome.actual_text == "净含量：600mL"
    assert outcome.decision_reason.startswith("provider_consensus_matched")


async def test_field_decision_fails_when_providers_agree_but_text_mismatches(field_plan: AgentFieldPlan) -> None:
    service = FieldDecisionService()

    outcome = await service.decide(
        field_plan=field_plan,
        expected_field=_expected_field(),
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：500mL"),
                    _provider("vllm_b", "净含量：500mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert outcome.status == VerificationStatus.FAIL
    assert outcome.decision_reason.startswith("provider_consensus_mismatch")


async def test_field_decision_uses_referee_when_providers_disagree(field_plan: AgentFieldPlan) -> None:
    referee = _StubRefereeGateway(
        RefereeDecision(
            final_text="净含量：600mL",
            confidence=0.91,
            rationale="provider_b_more_plausible",
            selected_candidate_id="cand-1",
            selected_provider_name="vllm_b",
            disagreeing_providers=["vllm_a"],
        )
    )
    service = FieldDecisionService(referee_gateway=referee)

    outcome = await service.decide(
        field_plan=field_plan,
        expected_field=_expected_field(),
        candidate_matrices=[
            _matrix(
                provider_results=[
                    _provider("vllm_a", "净含量：500mL"),
                    _provider("vllm_b", "净含量：600mL"),
                ]
            )
        ],
        trace_id="trace-test",
    )

    assert len(referee.calls) == 1
    assert referee.calls[0]["trace_id"] == "trace-test"
    assert outcome.status == VerificationStatus.PASS
    assert outcome.decision_reason == "referee:provider_b_more_plausible"
    assert outcome.selected_provider_name == "vllm_b"
    assert outcome.disagreeing_providers == ["vllm_a"]
