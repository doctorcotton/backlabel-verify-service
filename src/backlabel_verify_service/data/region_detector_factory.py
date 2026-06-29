from __future__ import annotations

from pathlib import Path

from backlabel_verify_service.application.ports import RegionDetector
from backlabel_verify_service.data.agent_env_config import agent_region_detect_cache_dir
from backlabel_verify_service.data.cached_region_detector import CachedRegionDetector
from backlabel_verify_service.data.openai_agent_tools import OpenAiRegionDetector


def build_region_detector(*, system_prompt: str) -> RegionDetector:
    base = OpenAiRegionDetector(system_prompt=system_prompt)
    cache_dir = agent_region_detect_cache_dir()
    if not cache_dir:
        return base
    return CachedRegionDetector(
        inner=base,
        cache_dir=Path(cache_dir),
        prompt_digest=base.prompt_digest,
        detect_max_side=base.detect_max_side,
    )
