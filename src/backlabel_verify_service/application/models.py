from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from backlabel_verify_service.domain.models import PipelineProfile, VerificationReport


class TaskStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(slots=True)
class ArtifactRecord:
    artifact_id: str
    task_id: str
    stage_name: str
    content_type: str
    provider_name: str
    content: str


@dataclass(slots=True)
class VerificationTask:
    task_id: str
    trace_id: str
    document_id: str
    pipeline_profile: PipelineProfile
    filename: str
    template_id: str | None
    debug: bool
    status: TaskStatus
    report: VerificationReport | None = None
    error_message: str | None = None
    artifacts: list[ArtifactRecord] = field(default_factory=list)
