from backlabel_verify_service.application.models import TaskStatus, VerificationTask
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
    )

    restored = deserialize_task(serialize_task(task))

    assert restored == task
    assert restored.status is TaskStatus.QUEUED
    assert restored.pipeline_profile is PipelineProfile.AGENT_BLOCK_VLM
