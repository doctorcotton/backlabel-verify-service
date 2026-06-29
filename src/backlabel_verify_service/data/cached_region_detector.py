from __future__ import annotations

import hashlib
import json
from pathlib import Path

from backlabel_verify_service.application.models import AgentFieldPlan, RegionCandidate
from backlabel_verify_service.application.ports import RegionDetector
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.observability.api_cache_stats import api_cache_stats


class CachedRegionDetector:
    provider_name = "cached-field-locator"

    def __init__(
        self,
        *,
        inner: RegionDetector,
        cache_dir: Path,
        prompt_digest: str,
        detect_max_side: float,
    ) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._prompt_digest = prompt_digest
        self._detect_max_side = detect_max_side
        self.provider_name = inner.provider_name

    async def detect(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
        attempt_index: int,
    ) -> list[RegionCandidate]:
        cache_key = self._build_cache_key(
            image_bytes=image_bytes,
            field_key=field_plan.field_key,
            max_candidates=max_candidates,
            attempt_index=attempt_index,
        )
        cache_path = self._cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            api_cache_stats.record_region_detect_hit()
            return self._load_candidates(cache_path)
        api_cache_stats.record_region_detect_miss()
        candidates = await self._inner.detect(
            field_plan=field_plan,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            max_candidates=max_candidates,
            attempt_index=attempt_index,
        )
        self._write_candidates(cache_path, candidates)
        return candidates

    def _build_cache_key(
        self,
        *,
        image_bytes: bytes,
        field_key: str,
        max_candidates: int,
        attempt_index: int,
    ) -> str:
        digest = hashlib.sha256(
            b"|".join(
                [
                    hashlib.sha256(image_bytes).digest(),
                    field_key.encode("utf-8"),
                    str(self._detect_max_side).encode("ascii"),
                    self._prompt_digest.encode("ascii"),
                    str(max_candidates).encode("ascii"),
                    str(attempt_index).encode("ascii"),
                ]
            )
        ).hexdigest()
        return digest

    def _load_candidates(self, cache_path: Path) -> list[RegionCandidate]:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return [
            RegionCandidate(
                candidate_id=str(item["candidateId"]),
                bounding_box=BoundingBox(
                    left=float(item["left"]),
                    top=float(item["top"]),
                    width=float(item["width"]),
                    height=float(item["height"]),
                ),
                score=float(item["score"]),
                rationale=str(item.get("rationale", "")),
            )
            for item in payload["candidates"]
        ]

    def _write_candidates(self, cache_path: Path, candidates: list[RegionCandidate]) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "candidates": [
                {
                    "candidateId": candidate.candidate_id,
                    "left": candidate.bounding_box.left,
                    "top": candidate.bounding_box.top,
                    "width": candidate.bounding_box.width,
                    "height": candidate.bounding_box.height,
                    "score": candidate.score,
                    "rationale": candidate.rationale,
                }
                for candidate in candidates
            ]
        }
        temp_path = cache_path.with_suffix(".json.tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(cache_path)
