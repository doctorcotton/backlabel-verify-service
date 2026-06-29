from __future__ import annotations

from dataclasses import dataclass, field

from backlabel_verify_service.application.models import BlockOcrHint, ParsedDocument, PlannedDocumentBlock
from backlabel_verify_service.domain.models import ArtifactStoragePointer, CanonicalExtractionItem, ExpectedField, PipelineProfile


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
    # 原始源文件信息单独保留，便于 SVG 这类结构化文档走更稳定的提取分支。
    source_filename: str | None = None
    source_file_bytes: bytes | None = None
    source_content_type: str | None = None
    parsed_document: ParsedDocument | None = None
    planned_blocks: list[PlannedDocumentBlock] | None = None
    block_ocr_hint: BlockOcrHint | None = None


@dataclass(slots=True)
class StageArtifact:
    stage_name: str
    provider_name: str
    content_type: str
    content: str | bytes | None = None
    always_include: bool = False
    summary: dict[str, object] = field(default_factory=dict)
    artifact_id: str | None = None
    storage_pointer: ArtifactStoragePointer | None = None


@dataclass(slots=True)
class StageMetric:
    stage_name: str
    provider_name: str
    status: str
    duration_ms: float
    block_id: str | None = None
    round_index: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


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
