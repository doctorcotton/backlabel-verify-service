from __future__ import annotations

import json
from pathlib import Path

import pytest

from backlabel_verify_service.application.models import AgentFieldPlan, RegionCandidate
from backlabel_verify_service.data.cached_region_detector import CachedRegionDetector
from backlabel_verify_service.domain.models import BoundingBox


class StubRegionDetector:
    provider_name = "stub-locator"
    calls = 0

    async def detect(
        self,
        *,
        field_plan: AgentFieldPlan,
        image_bytes: bytes,
        image_mime_type: str,
        max_candidates: int,
        attempt_index: int,
    ) -> list[RegionCandidate]:
        del field_plan, image_mime_type, max_candidates, attempt_index
        type(self).calls += 1
        return [
            RegionCandidate(
                candidate_id="c1",
                bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.4),
                score=0.9,
                rationale="stub",
            )
        ]


@pytest.mark.asyncio
async def test_cached_region_detector_hits_disk_cache(tmp_path: Path) -> None:
    StubRegionDetector.calls = 0
    inner = StubRegionDetector()
    cached = CachedRegionDetector(
        inner=inner,
        cache_dir=tmp_path,
        prompt_digest="prompt-digest",
        detect_max_side=1600.0,
    )
    field_plan = AgentFieldPlan(field_key="ingredients")
    image_bytes = b"png-image-bytes"

    first = await cached.detect(
        field_plan=field_plan,
        image_bytes=image_bytes,
        image_mime_type="image/png",
        max_candidates=3,
        attempt_index=1,
    )
    second = await cached.detect(
        field_plan=field_plan,
        image_bytes=image_bytes,
        image_mime_type="image/png",
        max_candidates=3,
        attempt_index=1,
    )

    assert len(first) == 1
    assert first[0].candidate_id == "c1"
    assert second[0].candidate_id == "c1"
    assert StubRegionDetector.calls == 1
    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1
    payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert payload["candidates"][0]["candidateId"] == "c1"
