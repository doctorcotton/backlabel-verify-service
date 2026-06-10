from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from backlabel_verify_service.domain.models import ArtifactReference, PipelineProfile, VerificationError, VerificationReport


class TaskStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(slots=True)
class VerificationTask:
    task_id: str
    trace_id: str
    document_id: str
    pipeline_profile: PipelineProfile
    filename: str
    source_file_bytes: bytes
    template_id: str | None
    debug: bool
    status: TaskStatus
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    finished_at: datetime | None = None
    report: VerificationReport | None = None
    error: VerificationError | None = None
    artifacts: list[ArtifactReference] = field(default_factory=list)
