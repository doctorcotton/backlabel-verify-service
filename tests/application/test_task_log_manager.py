import json

from backlabel_verify_service.application.task_log_manager import JsonlTaskLogManager


def test_task_log_manager_renders_jsonl_with_task_metadata() -> None:
    manager = JsonlTaskLogManager(
        task_id="task_1",
        trace_id="trace_1",
        pipeline_profile="agent_block_vlm",
    )

    manager.record(
        stage_name="page_layout_plan",
        event_name="chunk_plan_created",
        status="succeeded",
        payload={"chunkCount": 2},
        chunk_id="chunk_1",
        provider_name="block-manager-agent",
    )

    payload = manager.build_artifact().decode("utf-8").splitlines()
    assert len(payload) == 1
    item = json.loads(payload[0])
    assert item["task_id"] == "task_1"
    assert item["trace_id"] == "trace_1"
    assert item["pipeline_profile"] == "agent_block_vlm"
    assert item["stage_name"] == "page_layout_plan"
    assert item["event_name"] == "chunk_plan_created"
    assert item["chunk_id"] == "chunk_1"
