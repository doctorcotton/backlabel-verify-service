from __future__ import annotations

import asyncio
import io
import json
import os
from uuid import uuid4

import pytest
from PIL import Image

from backlabel_verify_service.application.chunk_decision_service import (
    ChunkDecisionService,
)
from backlabel_verify_service.application.models import VisionModelResponse
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutService,
)
from backlabel_verify_service.application.task_log_manager import (
    JsonlTaskLogManager,
)
from backlabel_verify_service.application.task_workflow import build_task_error
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
)
from backlabel_verify_service.data.artifact_store import (
    InMemoryArtifactContentStore,
)
from backlabel_verify_service.data.block_split_executor import (
    PillowBlockSplitExecutor,
)
from backlabel_verify_service.data.pi_agent_block_runtime import (
    PiAgentBlockWorkflowRuntime,
    PiRuntimeUnavailableError,
)
from backlabel_verify_service.data.pi_runtime_settings import PiRuntimeSettings


class StubPromptRegistry:
    def render(self, prompt_name: str) -> str:
        return prompt_name


class StubVisionClient:
    provider_name = "stub-ocr"
    tier = "primary"
    priority = 0

    async def generate_json(self, _request) -> VisionModelResponse:
        return VisionModelResponse(
            output_text=json.dumps(
                {
                    "text": "饮用水，白砂糖",
                    "confidence": 0.99,
                    "rationale": "清晰",
                },
                ensure_ascii=False,
            ),
            request_id="provider-request-1",
        )


async def test_pi_runtime_executes_full_certified_tool_flow_without_expected_text(
) -> None:
    socket_path = f"/tmp/backlabel-pi-{uuid4().hex}.sock"
    captured_start: dict[str, object] = {}

    async def handle(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        start = json.loads(await reader.readline())
        captured_start.update(start["payload"])
        run_id = start["runId"]
        await _send(writer, "ready", run_id, {"manifestDigest": "accepted"})
        plan = await _call_tool(
            reader,
            writer,
            run_id,
            "plan",
            "blocks.plan_and_split",
            "python-pillow-lossless",
            {
                "chunks": [
                    {
                        "chunkId": "ingredients",
                        "chunkType": "ingredients",
                        "left": 0,
                        "top": 0,
                        "width": 1.0,
                        "height": 1.0,
                        "readingOrder": 1,
                        "ignore": False,
                        "rationale": "正文",
                    }
                ]
            },
        )
        recognized = await _call_tool(
            reader,
            writer,
            run_id,
            "recognize",
            "blocks.recognize",
            "python-provider-fanout",
            {"chunkIds": ["ingredients"], "strategy": "primary"},
        )
        referee = await _call_tool(
            reader,
            writer,
            run_id,
            "referee",
            "blocks.referee",
            "python-chunk-decision",
            {"chunkIds": ["ingredients"]},
        )
        decision_id = referee["result"]["output"]["decisionIds"][0]
        submitted = await _call_tool(
            reader,
            writer,
            run_id,
            "submit",
            "review.submit",
            "python-evidence-validator",
            {
                "orderedChunkIds": ["ingredients"],
                "decisionIds": [decision_id],
                "evidenceIds": [
                    plan["result"]["artifactId"],
                    recognized["result"]["artifactId"],
                    referee["result"]["artifactId"],
                ],
                "abstain": False,
                "managerNotes": "证据完整",
            },
        )
        await _send(
            writer,
            "finish",
            run_id,
            {
                "status": "submitted",
                "selection": submitted["result"],
                "usage": {
                    "turns": 4,
                    "toolCalls": 4,
                    "providerToolCalls": 2,
                },
            },
        )
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_unix_server(handle, path=socket_path)
    store = InMemoryArtifactContentStore()
    runtime = PiAgentBlockWorkflowRuntime(
        settings=PiRuntimeSettings(socket_path=socket_path),
        manager_model=AgentModelSettings(
            api_key="python-host-secret-must-not-cross",
            base_url="https://gateway.example/v1",
            model="fake-model",
            api_mode="responses",
            timeout_seconds=30,
        ),
        prompt_registry=StubPromptRegistry(),
        block_split_executor=PillowBlockSplitExecutor(store),
        artifact_content_store=store,
        providers=[StubVisionClient()],
        provider_fanout_service=ProviderFanoutService(),
        chunk_decision_service=ChunkDecisionService(),
    )
    try:
        execution = await runtime.run_document(
            image_bytes=_png(),
            image_mime_type="image/png",
            task_id="task-1",
            trace_id="trace-1",
            debug=False,
            task_log_manager=JsonlTaskLogManager(
                task_id="task-1",
                trace_id="trace-1",
                pipeline_profile="agent_block_vlm",
            ),
            field_keys=["ingredients"],
        )
    finally:
        server.close()
        await server.wait_closed()
        if os.path.exists(socket_path):
            os.unlink(socket_path)

    serialized_start = json.dumps(captured_start, ensure_ascii=False)
    assert "expectedText" not in serialized_start
    assert "python-host-secret-must-not-cross" not in serialized_start
    assert execution.force_review_reason is None
    assert execution.decisions[0].recognized_text == "饮用水，白砂糖"
    assert [item.name for item in execution.runtime_artifacts] == [
        "pi_agent_manifest",
        "pi_agent_events",
        "pi_agent_final_selection",
    ]


async def test_pi_runtime_without_plan_uses_full_image_and_forces_review() -> None:
    socket_path = f"/tmp/backlabel-pi-{uuid4().hex}.sock"

    async def handle(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        start = json.loads(await reader.readline())
        await _send(writer, "ready", start["runId"], {})
        await _send(
            writer,
            "finish",
            start["runId"],
            {"status": "abstained", "selection": {}, "usage": {}},
        )
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_unix_server(handle, path=socket_path)
    store = InMemoryArtifactContentStore()
    runtime = _runtime(socket_path, store)
    try:
        execution = await runtime.run_document(
            image_bytes=_png(),
            image_mime_type="image/png",
            task_id="task-fallback",
            trace_id="trace-fallback",
            debug=False,
            task_log_manager=JsonlTaskLogManager(
                task_id="task-fallback",
                trace_id="trace-fallback",
                pipeline_profile="agent_block_vlm",
            ),
        )
    finally:
        server.close()
        await server.wait_closed()
        if os.path.exists(socket_path):
            os.unlink(socket_path)

    assert execution.force_review_reason == "pi_no_valid_plan_full_image_fallback"
    assert execution.split_chunks[0].chunk_id == "full-image-fallback"
    assert execution.decisions[0].recognized_text == "饮用水，白砂糖"


async def test_pi_runtime_unreachable_is_retryable_infrastructure_error() -> None:
    socket_path = f"/tmp/backlabel-pi-missing-{uuid4().hex}.sock"
    store = InMemoryArtifactContentStore()

    with pytest.raises(PiRuntimeUnavailableError, match="不可达") as caught:
        await _runtime(socket_path, store).run_document(
            image_bytes=_png(),
            image_mime_type="image/png",
            task_id="task-missing",
            trace_id="trace-missing",
            debug=False,
            task_log_manager=JsonlTaskLogManager(
                task_id="task-missing",
                trace_id="trace-missing",
                pipeline_profile="agent_block_vlm",
            ),
        )
    task_error = build_task_error(caught.value)
    assert task_error.code == "AGENT_RUNTIME_UNAVAILABLE"
    assert task_error.retryable is True


async def test_pi_runtime_cancellation_notifies_sidecar() -> None:
    socket_path = f"/tmp/backlabel-pi-{uuid4().hex}.sock"
    cancel_seen = asyncio.Event()

    async def handle(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        start = json.loads(await reader.readline())
        await _send(writer, "ready", start["runId"], {})
        while line := await reader.readline():
            message = json.loads(line)
            if message["type"] == "cancel":
                cancel_seen.set()
                break
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_unix_server(handle, path=socket_path)
    store = InMemoryArtifactContentStore()
    task = asyncio.create_task(
        _runtime(socket_path, store).run_document(
            image_bytes=_png(),
            image_mime_type="image/png",
            task_id="task-cancel",
            trace_id="trace-cancel",
            debug=False,
            task_log_manager=JsonlTaskLogManager(
                task_id="task-cancel",
                trace_id="trace-cancel",
                pipeline_profile="agent_block_vlm",
            ),
        )
    )
    try:
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(cancel_seen.wait(), timeout=1.0)
    finally:
        server.close()
        await server.wait_closed()
        if os.path.exists(socket_path):
            os.unlink(socket_path)


async def _call_tool(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    run_id: str,
    tool_call_id: str,
    capability: str,
    implementation_id: str,
    arguments: dict[str, object],
) -> dict[str, object]:
    await _send(
        writer,
        "tool_call",
        run_id,
        {
            "toolCallId": tool_call_id,
            "capability": capability,
            "implementationId": implementation_id,
            "implementationVersion": "1.0.0",
            "arguments": arguments,
        },
    )
    message = json.loads(await reader.readline())
    payload = message["payload"]
    assert payload["ok"] is True, payload
    return payload


async def _send(
    writer: asyncio.StreamWriter,
    message_type: str,
    run_id: str,
    payload: dict[str, object],
) -> None:
    writer.write(
        (
            json.dumps(
                {
                    "protocol": "pi-review-runtime/v1",
                    "type": message_type,
                    "runId": run_id,
                    "payload": payload,
                },
                ensure_ascii=False,
            )
            + "\n"
        ).encode()
    )
    await writer.drain()


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (120, 80), "white").save(output, format="PNG")
    return output.getvalue()


def _runtime(
    socket_path: str,
    store: InMemoryArtifactContentStore,
) -> PiAgentBlockWorkflowRuntime:
    return PiAgentBlockWorkflowRuntime(
        settings=PiRuntimeSettings(socket_path=socket_path),
        manager_model=AgentModelSettings(
            api_key="secret",
            base_url="https://gateway.example/v1",
            model="fake-model",
            api_mode="responses",
            timeout_seconds=30,
        ),
        prompt_registry=StubPromptRegistry(),
        block_split_executor=PillowBlockSplitExecutor(store),
        artifact_content_store=store,
        providers=[StubVisionClient()],
        provider_fanout_service=ProviderFanoutService(),
        chunk_decision_service=ChunkDecisionService(),
    )
