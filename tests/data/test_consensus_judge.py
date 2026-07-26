from backlabel_verify_service.data.consensus_judge import ConsensusJudge
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ConsensusCandidate,
    ConsensusStatus,
)


def test_consensus_judge_returns_agreed_for_normalized_match() -> None:
    judge = ConsensusJudge()

    decision = judge.decide(
        block_id="block_ingredients",
        candidates=[
            ConsensusCandidate(
                provider_name="vllm_a",
                round_index=1,
                text="净含量：600mL",
                confidence=0.97,
                normalized_text="净含量:600ml",
                bounding_box=BoundingBox(left=10, top=20, width=80, height=20),
            ),
            ConsensusCandidate(
                provider_name="vllm_b",
                round_index=1,
                text="净含量:600ml",
                confidence=0.95,
                normalized_text="净含量:600ml",
                bounding_box=BoundingBox(left=10, top=20, width=80, height=20),
            ),
            ConsensusCandidate(
                provider_name="kimi",
                round_index=1,
                text="净含量：600mL ",
                confidence=0.98,
                normalized_text="净含量:600ml",
                bounding_box=BoundingBox(left=10, top=20, width=80, height=20),
            ),
        ],
    )

    assert decision.status == ConsensusStatus.AGREED
    assert decision.final_text == "净含量：600mL"
    assert decision.disagreeing_providers == []


def test_consensus_judge_returns_review_for_key_token_conflict() -> None:
    judge = ConsensusJudge()

    decision = judge.decide(
        block_id="block_license",
        candidates=[
            ConsensusCandidate(
                provider_name="vllm_a",
                round_index=1,
                text="许可证编号：SC10642120250321",
                confidence=0.97,
                normalized_text="许可证编号:sc10642120250321",
                bounding_box=BoundingBox(left=10, top=20, width=120, height=20),
            ),
            ConsensusCandidate(
                provider_name="vllm_b",
                round_index=1,
                text="许可证编号：SC10642120250321",
                confidence=0.96,
                normalized_text="许可证编号:sc10642120250321",
                bounding_box=BoundingBox(left=10, top=20, width=120, height=20),
            ),
            ConsensusCandidate(
                provider_name="kimi",
                round_index=1,
                text="许可证编号：SC10642120250327",
                confidence=0.98,
                normalized_text="许可证编号:sc10642120250327",
                bounding_box=BoundingBox(left=10, top=20, width=120, height=20),
            ),
        ],
    )

    assert decision.status == ConsensusStatus.REVIEW
    assert decision.reason == "key_token_conflict"
    assert decision.disagreeing_providers == ["kimi"]
