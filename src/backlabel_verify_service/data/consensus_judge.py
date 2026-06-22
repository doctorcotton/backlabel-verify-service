from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from backlabel_verify_service.domain.models import ConsensusCandidate, ConsensusStatus


@dataclass(slots=True)
class ConsensusDecision:
    status: ConsensusStatus
    final_text: str
    reason: str
    disagreeing_providers: list[str]


class ConsensusJudge:
    # 共识判定只看候选文本，不依赖具体 provider 细节。
    def normalize_text(self, value: str) -> str:
        normalized = unicodedata.normalize("NFKC", value).strip().lower()
        normalized = normalized.replace("：", ":").replace("，", ",").replace("；", ";")
        normalized = re.sub(r"\bml\b", "ml", normalized)
        normalized = re.sub(r"\bmℓ\b", "ml", normalized)
        normalized = re.sub(r"\s+", " ", normalized)
        normalized = re.sub(r"\s*([,:;%])\s*", r"\1", normalized)
        return normalized

    def decide(
        self,
        *,
        block_id: str,
        candidates: list[ConsensusCandidate],
    ) -> ConsensusDecision:
        del block_id
        if not candidates:
            return ConsensusDecision(
                status=ConsensusStatus.REVIEW,
                final_text="",
                reason="no_candidates",
                disagreeing_providers=[],
            )

        latest_candidates = self._latest_candidates_by_provider(candidates)
        normalized_groups: dict[str, list[ConsensusCandidate]] = {}
        for candidate in latest_candidates:
            normalized_groups.setdefault(candidate.normalized_text, []).append(candidate)
        majority_group = max(
            normalized_groups.values(),
            key=lambda items: (len(items), max(item.confidence for item in items)),
        )
        majority_text = majority_group[0].normalized_text
        disagreeing_providers = [
            candidate.provider_name
            for candidate in latest_candidates
            if candidate.normalized_text != majority_text
        ]
        final_text = max(
            majority_group,
            key=lambda candidate: (candidate.confidence, -candidate.round_index),
        ).text.strip()
        if len(majority_group) >= 2 and not self._has_key_token_conflict(latest_candidates):
            return ConsensusDecision(
                status=ConsensusStatus.AGREED,
                final_text=final_text,
                reason="normalized_text_majority",
                disagreeing_providers=[],
            )
        if len(majority_group) >= 2 and self._has_key_token_conflict(latest_candidates):
            return ConsensusDecision(
                status=ConsensusStatus.REVIEW,
                final_text=final_text,
                reason="key_token_conflict",
                disagreeing_providers=disagreeing_providers,
            )
        return ConsensusDecision(
            status=ConsensusStatus.REVIEW,
            final_text=final_text,
            reason="candidate_mismatch",
            disagreeing_providers=disagreeing_providers or [candidate.provider_name for candidate in candidates],
        )

    def _latest_candidates_by_provider(self, candidates: list[ConsensusCandidate]) -> list[ConsensusCandidate]:
        latest_candidates: dict[str, ConsensusCandidate] = {}
        for candidate in candidates:
            current = latest_candidates.get(candidate.provider_name)
            if current is None or candidate.round_index >= current.round_index:
                latest_candidates[candidate.provider_name] = candidate
        return list(latest_candidates.values())

    def _has_key_token_conflict(self, candidates: list[ConsensusCandidate]) -> bool:
        token_sets = [self._extract_key_tokens(candidate.normalized_text) for candidate in candidates]
        non_empty_token_sets = [tokens for tokens in token_sets if tokens]
        if len(non_empty_token_sets) < 2:
            return False
        first = non_empty_token_sets[0]
        return any(tokens != first for tokens in non_empty_token_sets[1:])

    def _extract_key_tokens(self, value: str) -> tuple[str, ...]:
        tokens = re.findall(
            r"sc\d{6,}|q/[a-z0-9]+|\d+(?:\.\d+)?(?:mg|g|ml|kj|%)?|\d{8,}",
            value,
        )
        return tuple(sorted(set(tokens)))
