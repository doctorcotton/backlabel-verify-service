from backlabel_verify_service.application.models import (
    AgentRuntimeEngine,
    TaskStatus,
    VerificationTask,
)
from backlabel_verify_service.data.distributed.task_codec import (
    deserialize_task,
    serialize_task,
)
from backlabel_verify_service.domain.models import PipelineProfile


def test_verification_task_codec_round_trips_nested_domain_types() -> None:
    task = VerificationTask(
        task_id="task-1",
        trace_id="trace-1",
        document_id="doc-1",
        pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        filename="label.png",
        content_type="image/png",
        template_id=None,
        debug=False,
        status=TaskStatus.QUEUED,
        agent_runtime_engine=AgentRuntimeEngine.PI_AGENT,
    )

    restored = deserialize_task(serialize_task(task))

    assert restored == task
    assert restored.status is TaskStatus.QUEUED
    assert restored.pipeline_profile is PipelineProfile.AGENT_BLOCK_VLM
    assert restored.agent_runtime_engine is AgentRuntimeEngine.PI_AGENT


def test_task_codec_keeps_old_payload_compatible_without_runtime_engine() -> None:
    task = VerificationTask(
        task_id="task-old",
        trace_id="trace-old",
        document_id=None,
        pipeline_profile=PipelineProfile.AGENT_BLOCK_VLM,
        filename="old.png",
        content_type="image/png",
        template_id=None,
        debug=False,
        status=TaskStatus.QUEUED,
    )
    payload = serialize_task(task)
    payload.pop("agent_runtime_engine", None)

    restored = deserialize_task(payload)

    assert restored.agent_runtime_engine is None
