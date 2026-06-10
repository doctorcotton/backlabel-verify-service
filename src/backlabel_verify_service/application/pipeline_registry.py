from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from backlabel_verify_service.domain.models import PipelineProfile


ProviderStageRecorder = Callable[[str, str, float, str], None]


@dataclass(slots=True)
class PipelineContext:
    task_id: str
    trace_id: str
    filename: str
    file_bytes: bytes
    document_id: str
    template_id: str | None
    debug: bool
    pipeline_profile: PipelineProfile
    provider_stage_recorder: ProviderStageRecorder

    def record_provider_stage(
        self,
        *,
        provider_name: str,
        stage_name: str,
        duration_ms: float,
        status: str = "succeeded",
    ) -> None:
        self.provider_stage_recorder(provider_name, stage_name, duration_ms, status)


class PipelineRegistry:
    def __init__(self, runners: list[object]) -> None:
        self._runners = {runner.profile: runner for runner in runners}

    def get_runner(self, profile: PipelineProfile) -> object:
        return self._runners[profile]

    def list_capabilities(self) -> list[dict[str, object]]:
        return [
            {
                "pipelineProfile": profile.value,
                "providers": runner.providers,
            }
            for profile, runner in self._runners.items()
        ]
