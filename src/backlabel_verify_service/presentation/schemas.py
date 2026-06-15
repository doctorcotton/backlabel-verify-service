from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ArtifactReferencePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    artifactId: str
    stageName: str
    providerName: str
    contentType: str
    storageUri: str
    summary: dict[str, object]


class VerificationErrorPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    retryable: bool


class VerificationEvidencePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    providerName: str
    confidence: float
    pipelineProfile: str
    sourceStage: str
    boundingBox: dict[str, float] | None = None


class TaskPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    taskId: str
    traceId: str
    documentId: str
    pipelineProfile: str
    status: str
    createdAt: str
    startedAt: str | None
    finishedAt: str | None
    error: VerificationErrorPayload | None = None
    report: dict[str, object] | None = None
