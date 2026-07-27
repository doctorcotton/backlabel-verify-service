from __future__ import annotations

from backlabel_verify_service.application.pipeline_registry import (
    PipelineNotSupportedError,
)
from backlabel_verify_service.application.ports import (
    SourceDocumentPreprocessError,
    StructuredDocumentParseError,
)
from backlabel_verify_service.domain.models import VerificationError


class SourceFileMissingError(RuntimeError):
    pass


class ExpectedFieldsNotFoundError(LookupError):
    pass


class PipelineResultInvalidError(RuntimeError):
    pass


class ProviderInvocationError(RuntimeError):
    pass


class AgentRuntimeInfrastructureError(RuntimeError):
    pass


def build_task_error(error: Exception) -> VerificationError:
    if isinstance(error, SourceFileMissingError):
        return VerificationError(code="SOURCE_FILE_MISSING", message=str(error), retryable=False)
    if isinstance(error, SourceDocumentPreprocessError):
        return VerificationError(code="SOURCE_FILE_PREPROCESS_FAILED", message=str(error), retryable=False)
    if isinstance(error, StructuredDocumentParseError):
        return VerificationError(code="STRUCTURED_DOCUMENT_PARSE_FAILED", message=str(error), retryable=False)
    if isinstance(error, PipelineNotSupportedError):
        return VerificationError(code="PIPELINE_NOT_SUPPORTED", message=str(error), retryable=False)
    if isinstance(error, ExpectedFieldsNotFoundError):
        return VerificationError(code="EXPECTED_FIELDS_NOT_FOUND", message=str(error), retryable=False)
    if isinstance(error, PipelineResultInvalidError):
        return VerificationError(code="PIPELINE_RESULT_INVALID", message=str(error), retryable=False)
    if isinstance(error, TimeoutError):
        return VerificationError(code="PROVIDER_TIMEOUT", message=str(error), retryable=True)
    if isinstance(error, AgentRuntimeInfrastructureError):
        return VerificationError(
            code="AGENT_RUNTIME_UNAVAILABLE",
            message=str(error),
            retryable=True,
        )
    if isinstance(error, ProviderInvocationError):
        return VerificationError(code="PROVIDER_INVOCATION_FAILED", message=str(error), retryable=False)
    return VerificationError(code="TASK_EXECUTION_FAILED", message=str(error), retryable=False)
