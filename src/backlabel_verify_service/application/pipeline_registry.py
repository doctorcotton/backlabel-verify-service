from __future__ import annotations

from dataclasses import dataclass, field

from backlabel_verify_service.domain.models import CanonicalExtractionItem, ExpectedField, PipelineProfile


@dataclass(slots=True)
class PipelineContext:
    # pipeline 上下文只暴露执行所需的领域入参，不暴露仓储细节。
    task_id: str
    trace_id: str
    filename: str
    file_bytes: bytes
    document_id: str
    template_id: str | None
    debug: bool
    pipeline_profile: PipelineProfile
    expected_fields: list[ExpectedField]


@dataclass(slots=True)
class StageArtifact:
    stage_name: str
    provider_name: str
    content_type: str
    content: str
    always_include: bool = False
    summary: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class StageMetric:
    stage_name: str
    provider_name: str
    status: str
    duration_ms: float


@dataclass(slots=True)
class PipelineRunResult:
    extraction_items: list[CanonicalExtractionItem]
    stage_artifacts: list[StageArtifact] = field(default_factory=list)
    stage_metrics: list[StageMetric] = field(default_factory=list)
    provider_events: list[dict[str, object]] = field(default_factory=list)


class PipelineNotSupportedError(LookupError):
    pass


class PipelineRegistry:
    def __init__(self, runners: list[object]) -> None:
        self._runners = {runner.profile: runner for runner in runners}

    def get_runner(self, profile: PipelineProfile) -> object:
        runner = self._runners.get(profile)
        if runner is None:
            raise PipelineNotSupportedError(profile.value)
        return runner

    def list_capabilities(self) -> list[dict[str, object]]:
        return [
            {
                "pipelineProfile": profile.value,
                "providers": runner.providers,
            }
            for profile, runner in self._runners.items()
        ]
