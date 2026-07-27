from __future__ import annotations

import asyncio
import base64
import io
import json
from dataclasses import asdict
from time import perf_counter
from uuid import uuid4

from PIL import Image

from backlabel_verify_service.application.block_evidence_service import (
    BlockEvidenceService,
)
from backlabel_verify_service.application.chunk_decision_service import (
    ChunkDecisionService,
)
from backlabel_verify_service.application.models import (
    AgentRuntimeArtifact,
    AgentRuntimeEngine,
    BlockAgentExecution,
    BlockPlan,
    ChunkDecisionOutcome,
    ChunkOcrMatrix,
    PlannedChunk,
    SplitChunkArtifact,
    StageMetricRecord,
)
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    BlockSplitExecutor,
    PiModelTurnLease,
    PromptRegistry,
    TaskLogManager,
    TelemetryRecorder,
    VisionModelClient,
)
from backlabel_verify_service.application.provider_fanout_service import (
    ProviderFanoutService,
)
from backlabel_verify_service.application.review_tool_registry import (
    EvidenceEnvelope,
    FrozenReviewToolManifest,
    JsonValue,
    ReviewToolCapability,
    ReviewToolDescriptor,
    ReviewToolRegistry,
    build_evidence_envelope,
)
from backlabel_verify_service.application.task_workflow.errors import (
    AgentRuntimeInfrastructureError,
)
from backlabel_verify_service.data.agent_runtime_settings import (
    AgentModelSettings,
)
from backlabel_verify_service.data.pi_model_turn_lease import (
    LocalPiModelTurnLease,
)
from backlabel_verify_service.data.pi_review_protocol import (
    PI_REVIEW_PROTOCOL_VERSION,
    PiProtocolMessage,
    decode_message,
    encode_message,
)
from backlabel_verify_service.data.pi_runtime_settings import PiRuntimeSettings
from backlabel_verify_service.domain.models import BoundingBox


class PiRuntimeUnavailableError(AgentRuntimeInfrastructureError):
    pass


class PiAgentBlockWorkflowRuntime:
    def __init__(
        self,
        *,
        settings: PiRuntimeSettings,
        manager_model: AgentModelSettings,
        prompt_registry: PromptRegistry,
        block_split_executor: BlockSplitExecutor,
        artifact_content_store: ArtifactContentStore,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        chunk_decision_service: ChunkDecisionService,
        model_turn_lease: PiModelTurnLease | None = None,
        telemetry_recorder: TelemetryRecorder | None = None,
    ) -> None:
        self._settings = settings
        self._manager_model = manager_model
        self._block_split_executor = block_split_executor
        self._block_evidence_service = BlockEvidenceService(
            prompt_registry=prompt_registry,
            artifact_content_store=artifact_content_store,
            providers=providers,
            provider_fanout_service=provider_fanout_service,
        )
        self._chunk_decision_service = chunk_decision_service
        self._model_turn_lease = model_turn_lease or LocalPiModelTurnLease(
            settings.max_concurrent_runs
        )
        self._telemetry_recorder = telemetry_recorder

    async def ping(self) -> None:
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self._settings.socket_path),
                timeout=1.0,
            )
        except (OSError, TimeoutError) as error:
            raise PiRuntimeUnavailableError(
                f"Pi Sidecar 不可达: {self._settings.socket_path}"
            ) from error
        del reader
        writer.close()
        await writer.wait_closed()

    async def run_document(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        task_id: str,
        trace_id: str,
        debug: bool,
        task_log_manager: TaskLogManager,
        agent_runtime_engine: AgentRuntimeEngine | None = None,
        field_keys: list[str] | None = None,
    ) -> BlockAgentExecution:
        del debug, agent_runtime_engine
        run_id = f"pi_{uuid4().hex}"
        self._record_pi_event("run", "started")
        state = _PiEvidenceState(
            task_id=task_id,
            trace_id=trace_id,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            block_split_executor=self._block_split_executor,
            block_evidence_service=self._block_evidence_service,
            chunk_decision_service=self._chunk_decision_service,
            task_log_manager=task_log_manager,
        )
        registry = state.build_registry()
        manifest = registry.freeze()
        events: list[dict[str, JsonValue]] = []
        start_payload = self._build_start_payload(
            task_id=task_id,
            trace_id=trace_id,
            image_bytes=image_bytes,
            field_keys=field_keys or [],
            manifest=manifest,
        )
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self._settings.socket_path),
                timeout=3.0,
            )
        except (OSError, TimeoutError) as error:
            self._record_pi_event("sidecar_disconnect", "failed")
            raise PiRuntimeUnavailableError(
                f"Pi Sidecar 不可达: {self._settings.socket_path}"
            ) from error
        try:
            writer.write(
                encode_message(
                    PiProtocolMessage(
                        protocol=PI_REVIEW_PROTOCOL_VERSION,
                        message_type="start",
                        run_id=run_id,
                        payload=start_payload,
                    )
                )
            )
            await writer.drain()
            finish_payload = await asyncio.wait_for(
                self._drive_protocol(
                    reader=reader,
                    writer=writer,
                    run_id=run_id,
                    registry=registry,
                    state=state,
                    events=events,
                ),
                timeout=self._settings.run_timeout_seconds + 5,
            )
        except asyncio.CancelledError:
            await self._cancel(writer, run_id, "python_coroutine_cancelled")
            raise
        except TimeoutError as error:
            await self._cancel(writer, run_id, "python_run_timeout")
            self._record_pi_event("budget_exhausted", "timeout")
            raise PiRuntimeUnavailableError("Pi Sidecar 运行超时") from error
        except (OSError, EOFError) as error:
            self._record_pi_event("sidecar_disconnect", "failed")
            raise PiRuntimeUnavailableError("Pi Sidecar 协议连接中断") from error
        finally:
            await self._model_turn_lease.release_run(run_id)
            writer.close()
            await writer.wait_closed()
        force_review_reason = state.apply_final_selection(finish_payload)
        if state.block_plan is None:
            await state.build_full_image_fallback()
            force_review_reason = "pi_no_valid_plan_full_image_fallback"
        state.fill_unfinished_decisions()
        self._record_pi_event(
            "run",
            "review" if force_review_reason else "succeeded",
        )
        return state.build_execution(
            runtime_artifacts=[
                AgentRuntimeArtifact(
                    name="pi_agent_manifest",
                    content=json.dumps(manifest.as_dict(), ensure_ascii=False),
                    summary={
                        "manifestDigest": manifest.digest,
                        "toolCount": len(manifest.descriptors),
                    },
                ),
                AgentRuntimeArtifact(
                    name="pi_agent_events",
                    content="\n".join(
                        json.dumps(item, ensure_ascii=False) for item in events
                    ),
                    summary={"eventCount": len(events)},
                ),
                AgentRuntimeArtifact(
                    name="pi_agent_final_selection",
                    content=json.dumps(finish_payload, ensure_ascii=False),
                    summary={
                        "status": finish_payload.get("status"),
                        "forceReviewReason": force_review_reason,
                    },
                ),
            ],
            force_review_reason=force_review_reason,
        )

    async def _drive_protocol(
        self,
        *,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        run_id: str,
        registry: ReviewToolRegistry,
        state: "_PiEvidenceState",
        events: list[dict[str, JsonValue]],
    ) -> dict[str, JsonValue]:
        while True:
            line = await reader.readline()
            if not line:
                raise EOFError("Pi Sidecar 提前关闭连接")
            message = decode_message(line)
            if message.run_id not in {run_id, "unassigned"}:
                raise PiRuntimeUnavailableError("Pi Sidecar 返回了错误 runId")
            if message.message_type == "ready":
                events.append({"name": "ready", **message.payload})
                continue
            if message.message_type == "event":
                events.append(dict(message.payload))
                event_name = str(message.payload.get("name", "event"))
                self._record_pi_event(
                    event_name,
                    "exhausted"
                    if event_name == "budget_exhausted"
                    else "observed",
                )
                token_usage = message.payload.get("tokenUsage")
                if isinstance(token_usage, dict):
                    total_tokens = token_usage.get("totalTokens")
                    if isinstance(total_tokens, (int, float)):
                        self._record_pi_event(
                            "model_tokens",
                            "observed",
                            value=float(total_tokens),
                        )
                continue
            if message.message_type == "tool_call":
                response = await self._execute_tool_call(
                    run_id=run_id,
                    registry=registry,
                    state=state,
                    payload=message.payload,
                )
                writer.write(
                    encode_message(
                        PiProtocolMessage(
                            protocol=PI_REVIEW_PROTOCOL_VERSION,
                            message_type="tool_result",
                            run_id=run_id,
                            payload=response,
                        )
                    )
                )
                await writer.drain()
                continue
            if message.message_type == "finish":
                return dict(message.payload)
            if message.message_type == "error":
                code = str(message.payload.get("code", "pi_runtime_error"))
                detail = str(message.payload.get("message", "Pi Sidecar 执行失败"))
                raise PiRuntimeUnavailableError(f"{code}: {detail}")
            raise PiRuntimeUnavailableError(
                f"Pi Sidecar 返回未知消息: {message.message_type}"
            )

    async def _execute_tool_call(
        self,
        *,
        run_id: str,
        registry: ReviewToolRegistry,
        state: "_PiEvidenceState",
        payload: dict[str, JsonValue],
    ) -> dict[str, JsonValue]:
        tool_call_id = payload.get("toolCallId")
        capability_value = payload.get("capability")
        implementation_id = payload.get("implementationId")
        arguments = payload.get("arguments")
        if (
            not isinstance(tool_call_id, str)
            or not isinstance(capability_value, str)
            or not isinstance(implementation_id, str)
            or not isinstance(arguments, dict)
        ):
            return {
                "toolCallId": str(tool_call_id or ""),
                "ok": False,
                "error": "tool_call 参数不完整",
            }
        if capability_value == "runtime.provider_lease":
            return await self._update_model_turn_lease(
                run_id=run_id,
                tool_call_id=tool_call_id,
                arguments=arguments,
            )
        try:
            started_at = perf_counter()
            capability = ReviewToolCapability(capability_value)
            evidence, cached = await registry.execute(
                capability=capability,
                implementation_id=implementation_id,
                arguments=arguments,
            )
            state.evidence_by_id[evidence.artifact_id] = evidence
            state.task_log_manager.record(
                stage_name="pi_agent_tool",
                event_name="tool_finished",
                status="succeeded",
                payload={
                    "capability": capability.value,
                    "implementationId": implementation_id,
                    "artifactId": evidence.artifact_id,
                    "cacheHit": cached,
                    "providerRequestId": evidence.provider_request_id,
                },
            )
            self._record_pi_event(
                "tool_call",
                "succeeded",
                capability=capability.value,
                implementation_id=implementation_id,
                duration_ms=(perf_counter() - started_at) * 1000,
                cache_hit=cached,
            )
            return {
                "toolCallId": tool_call_id,
                "ok": True,
                "cached": cached,
                "result": _evidence_to_wire(evidence),
            }
        except Exception as error:
            state.task_log_manager.record(
                stage_name="pi_agent_tool",
                event_name="tool_failed",
                status="failed",
                payload={
                    "capability": str(capability_value),
                    "implementationId": str(implementation_id),
                    "errorType": type(error).__name__,
                },
            )
            self._record_pi_event(
                "tool_call",
                "failed",
                capability=str(capability_value),
                implementation_id=str(implementation_id),
            )
            return {
                "toolCallId": tool_call_id,
                "ok": False,
                "error": str(error),
            }

    async def _update_model_turn_lease(
        self,
        *,
        run_id: str,
        tool_call_id: str,
        arguments: dict[str, JsonValue],
    ) -> dict[str, JsonValue]:
        action = arguments.get("action")
        turn_id = arguments.get("turnId")
        if not isinstance(turn_id, str) or action not in {"acquire", "release"}:
            return {
                "toolCallId": tool_call_id,
                "ok": False,
                "error": "runtime.provider_lease 参数不合法",
            }
        if action == "acquire":
            wait_ms = await self._model_turn_lease.acquire(run_id, turn_id)
            self._record_pi_event(
                "model_turn_lease_wait",
                "succeeded",
                value=wait_ms,
            )
            return {
                "toolCallId": tool_call_id,
                "ok": True,
                "result": {"action": action, "turnId": turn_id, "waitMs": wait_ms},
            }
        await self._model_turn_lease.release(run_id, turn_id)
        return {
            "toolCallId": tool_call_id,
            "ok": True,
            "result": {"action": action, "turnId": turn_id},
        }

    def _record_pi_event(
        self,
        event_name: str,
        status: str,
        *,
        capability: str = "",
        implementation_id: str = "",
        duration_ms: float | None = None,
        cache_hit: bool | None = None,
        value: float | None = None,
    ) -> None:
        if self._telemetry_recorder is None:
            return
        self._telemetry_recorder.record_pi_runtime_event(
            event_name=event_name,
            status=status,
            capability=capability,
            implementation_id=implementation_id,
            duration_ms=duration_ms,
            cache_hit=cache_hit,
            value=value,
        )

    def _build_start_payload(
        self,
        *,
        task_id: str,
        trace_id: str,
        image_bytes: bytes,
        field_keys: list[str],
        manifest: FrozenReviewToolManifest,
    ) -> dict[str, JsonValue]:
        preview, width, height = _build_preview(image_bytes)
        api_mode = (
            "openai-completions"
            if self._manager_model.api_mode == "chat_completions"
            else "openai-responses"
        )
        return {
            "taskId": task_id,
            "traceId": trace_id,
            "fieldKeys": field_keys,
            "image": {
                "mimeType": "image/png",
                "base64": base64.b64encode(preview).decode("ascii"),
                "width": width,
                "height": height,
            },
            "model": {
                "id": self._manager_model.model,
                "api": api_mode,
                "baseUrl": self._manager_model.base_url,
            },
            "tools": [
                {
                    "capability": item.capability.value,
                    "implementationId": item.implementation_id,
                    "implementationVersion": item.implementation_version,
                    "providerBacked": item.provider_backed,
                    "description": item.description,
                    "inputSchema": dict(item.input_schema),
                }
                for item in manifest.descriptors
            ],
            "budgets": {
                "maxTurns": self._settings.max_turns,
                "maxToolCalls": self._settings.max_tool_calls,
                "maxProviderToolCalls": self._settings.max_provider_tool_calls,
                "timeoutMs": self._settings.run_timeout_seconds * 1000,
            },
            "manifestDigest": manifest.digest,
        }

    async def _cancel(
        self,
        writer: asyncio.StreamWriter,
        run_id: str,
        reason: str,
    ) -> None:
        if writer.is_closing():
            return
        writer.write(
            encode_message(
                PiProtocolMessage(
                    protocol=PI_REVIEW_PROTOCOL_VERSION,
                    message_type="cancel",
                    run_id=run_id,
                    payload={"reason": reason},
                )
            )
        )
        try:
            await asyncio.shield(writer.drain())
        except (OSError, ConnectionError):
            return


class _PiEvidenceState:
    def __init__(
        self,
        *,
        task_id: str,
        trace_id: str,
        image_bytes: bytes,
        image_mime_type: str,
        block_split_executor: BlockSplitExecutor,
        block_evidence_service: BlockEvidenceService,
        chunk_decision_service: ChunkDecisionService,
        task_log_manager: TaskLogManager,
    ) -> None:
        self.task_id = task_id
        self.trace_id = trace_id
        self.image_bytes = image_bytes
        self.image_mime_type = image_mime_type
        self.block_split_executor = block_split_executor
        self.block_evidence_service = block_evidence_service
        self.chunk_decision_service = chunk_decision_service
        self.task_log_manager = task_log_manager
        self.block_plan: BlockPlan | None = None
        self.split_chunks_by_id: dict[str, SplitChunkArtifact] = {}
        self.matrices_by_chunk_id: dict[str, ChunkOcrMatrix] = {}
        self.decisions_by_id: dict[str, ChunkDecisionOutcome] = {}
        self.decision_id_by_chunk: dict[str, str] = {}
        self.evidence_by_id: dict[str, EvidenceEnvelope] = {}
        self.stage_metrics: list[StageMetricRecord] = []
        self.plan_attempts = 0
        self.submitted_selection: dict[str, JsonValue] | None = None

    def build_registry(self) -> ReviewToolRegistry:
        registry = ReviewToolRegistry()
        descriptors_and_handlers = (
            (
                ReviewToolDescriptor(
                    capability=ReviewToolCapability.PLAN_AND_SPLIT,
                    implementation_id="python-pillow-lossless",
                    implementation_version="1.0.0",
                    certified=True,
                    agent_selectable=True,
                    description="生成或修订矩形块计划，并执行无损 PNG 切块；最多两次。",
                    input_schema=_plan_schema(),
                ),
                self.plan_and_split,
            ),
            (
                ReviewToolDescriptor(
                    capability=ReviewToolCapability.INSPECT,
                    implementation_id="python-preview",
                    implementation_version="1.0.0",
                    certified=True,
                    agent_selectable=True,
                    description="查看一个已切分块的视觉预览。",
                    input_schema=_chunk_ids_schema(single=True),
                ),
                self.inspect,
            ),
            (
                ReviewToolDescriptor(
                    capability=ReviewToolCapability.RECOGNIZE,
                    implementation_id="python-provider-fanout",
                    implementation_version="1.0.0",
                    certified=True,
                    agent_selectable=True,
                    provider_backed=True,
                    description="使用现有 Provider Fanout 识别块文字，仅允许 primary/cascade。",
                    input_schema=_recognize_schema(),
                ),
                self.recognize,
            ),
            (
                ReviewToolDescriptor(
                    capability=ReviewToolCapability.REFEREE,
                    implementation_id="python-chunk-decision",
                    implementation_version="1.0.0",
                    certified=True,
                    agent_selectable=True,
                    provider_backed=True,
                    description="基于已存在 OCR matrix 生成可引用 decision evidence。",
                    input_schema=_chunk_ids_schema(single=False),
                ),
                self.referee,
            ),
            (
                ReviewToolDescriptor(
                    capability=ReviewToolCapability.SUBMIT,
                    implementation_id="python-evidence-validator",
                    implementation_version="1.0.0",
                    certified=True,
                    agent_selectable=True,
                    description="只引用已有 decision/evidence ID 提交最终选择，或明确 abstain。",
                    input_schema=_submit_schema(),
                ),
                self.submit,
            ),
        )
        for descriptor, handler in descriptors_and_handlers:
            registry.register(descriptor, handler, default=True)
        return registry

    async def plan_and_split(
        self,
        arguments: dict[str, JsonValue],
    ) -> EvidenceEnvelope:
        self.plan_attempts += 1
        if self.plan_attempts > 2:
            raise RuntimeError("blocks.plan_and_split 最多允许两次")
        raw_chunks = arguments.get("chunks")
        if not isinstance(raw_chunks, list) or not raw_chunks:
            raise ValueError("chunks 必须是非空数组")
        chunks = [_parse_planned_chunk(item) for item in raw_chunks]
        plan = BlockPlan(chunks=chunks)
        started_at = perf_counter()
        split_chunks = await self.block_split_executor.split(
            image_bytes=self.image_bytes,
            image_mime_type=self.image_mime_type,
            block_plan=plan,
            task_id=self.task_id,
            trace_id=self.trace_id,
        )
        self.block_plan = plan
        self.split_chunks_by_id = {
            item.chunk_id: item for item in split_chunks
        }
        self.matrices_by_chunk_id.clear()
        self.decisions_by_id.clear()
        self.decision_id_by_chunk.clear()
        self.stage_metrics.append(
            StageMetricRecord(
                stage_name="block_split_execute",
                provider_name=self.block_split_executor.provider_name,
                status="succeeded",
                duration_ms=(perf_counter() - started_at) * 1000,
            )
        )
        output: dict[str, JsonValue] = {
            "chunks": [
                {
                    "chunkId": item.chunk_id,
                    "chunkType": item.chunk_type,
                    "width": item.width,
                    "height": item.height,
                    "readingOrder": item.reading_order,
                    "ignore": item.ignore,
                }
                for item in split_chunks
            ]
        }
        return build_evidence_envelope(
            descriptor=self._descriptor(ReviewToolCapability.PLAN_AND_SPLIT),
            arguments=arguments,
            output=output,
        )

    async def inspect(
        self,
        arguments: dict[str, JsonValue],
    ) -> EvidenceEnvelope:
        chunk = self._require_chunk(arguments.get("chunkId"))
        content = await self.block_evidence_service.load_chunk_image_bytes(
            chunk
        )
        preview, width, height = _build_preview(content)
        output: dict[str, JsonValue] = {
            "chunkId": chunk.chunk_id,
            "mimeType": "image/png",
            "imageBase64": base64.b64encode(preview).decode("ascii"),
            "width": width,
            "height": height,
        }
        return build_evidence_envelope(
            descriptor=self._descriptor(ReviewToolCapability.INSPECT),
            arguments=arguments,
            output=output,
        )

    async def recognize(
        self,
        arguments: dict[str, JsonValue],
    ) -> EvidenceEnvelope:
        raw_ids = arguments.get("chunkIds")
        chunk_ids = self._resolve_chunk_ids(raw_ids)
        strategy = arguments.get("strategy", "cascade")
        if strategy not in {"primary", "cascade"}:
            raise ValueError("blocks.recognize strategy 只允许 primary 或 cascade")
        provider_request_ids: list[str] = []
        token_usage = {"prompt": 0, "completion": 0, "total": 0}
        diagnostics: dict[str, JsonValue] = {"providerErrors": []}
        for chunk_id in chunk_ids:
            (
                matrix,
                metrics,
                request_ids,
                chunk_token_usage,
            ) = await self.block_evidence_service.recognize(
                chunk=self.split_chunks_by_id[chunk_id],
                strategy=str(strategy),
                task_log_manager=self.task_log_manager,
            )
            self.stage_metrics.extend(metrics)
            self.matrices_by_chunk_id[chunk_id] = matrix
            provider_request_ids.extend(request_ids)
            for name, value in chunk_token_usage.items():
                token_usage[name] += value
            errors = [
                item.error_message
                for item in matrix.provider_results
                if item.error_message
            ]
            if errors:
                provider_errors = diagnostics["providerErrors"]
                assert isinstance(provider_errors, list)
                provider_errors.extend(errors)
        output: dict[str, JsonValue] = {
            "chunks": [
                {
                    "chunkId": chunk_id,
                    "providerResults": [
                        {
                            "providerName": item.provider_name,
                            "text": item.text,
                            "confidence": item.confidence,
                            "rationale": item.rationale,
                            "errorMessage": item.error_message,
                        }
                        for item in self.matrices_by_chunk_id[
                            chunk_id
                        ].provider_results
                    ],
                }
                for chunk_id in chunk_ids
            ]
        }
        return build_evidence_envelope(
            descriptor=self._descriptor(ReviewToolCapability.RECOGNIZE),
            arguments=arguments,
            output=output,
            provider_request_id=provider_request_ids[0]
            if provider_request_ids
            else None,
            diagnostics=diagnostics,
            token_usage=token_usage,
        )

    async def referee(
        self,
        arguments: dict[str, JsonValue],
    ) -> EvidenceEnvelope:
        chunk_ids = self._resolve_chunk_ids(arguments.get("chunkIds"))
        decision_ids: list[str] = []
        decisions: list[dict[str, JsonValue]] = []
        for chunk_id in chunk_ids:
            matrix = self.matrices_by_chunk_id.get(chunk_id)
            if matrix is None:
                raise RuntimeError(
                    f"块 {chunk_id} 尚无 OCR evidence，必须先调用 blocks.recognize"
                )
            started_at = perf_counter()
            decision = await self.chunk_decision_service.decide(
                matrix=matrix,
                trace_id=self.trace_id,
            )
            decision_id = f"decision_{chunk_id}_{uuid4().hex[:16]}"
            self.decisions_by_id[decision_id] = decision
            self.decision_id_by_chunk[chunk_id] = decision_id
            decision_ids.append(decision_id)
            decisions.append(
                {
                    "decisionId": decision_id,
                    "chunkId": chunk_id,
                    "recognizedText": decision.recognized_text,
                    "confidence": decision.confidence,
                    "selectedProviderName": decision.selected_provider_name,
                    "decisionReason": decision.decision_reason,
                }
            )
            self.stage_metrics.append(
                StageMetricRecord(
                    stage_name="block_referee_decision",
                    provider_name="block-referee",
                    status="succeeded",
                    duration_ms=(perf_counter() - started_at) * 1000,
                    block_id=chunk_id,
                )
            )
        return build_evidence_envelope(
            descriptor=self._descriptor(ReviewToolCapability.REFEREE),
            arguments=arguments,
            output={"decisionIds": decision_ids, "decisions": decisions},
            confidence=min(
                (item["confidence"] for item in decisions),
                default=0.0,
            ),
        )

    async def submit(
        self,
        arguments: dict[str, JsonValue],
    ) -> EvidenceEnvelope:
        abstain = arguments.get("abstain")
        ordered_chunk_ids = arguments.get("orderedChunkIds", [])
        decision_ids = arguments.get("decisionIds", [])
        evidence_ids = arguments.get("evidenceIds", [])
        if not isinstance(abstain, bool):
            raise ValueError("review.submit 必须显式提供 abstain")
        if not isinstance(decision_ids, list) or not all(
            isinstance(item, str) for item in decision_ids
        ):
            raise ValueError("decisionIds 必须是字符串数组")
        if not isinstance(ordered_chunk_ids, list) or not all(
            isinstance(item, str) for item in ordered_chunk_ids
        ):
            raise ValueError("orderedChunkIds 必须是字符串数组")
        expected_order = [item.chunk_id for item in self._ordered_chunks()]
        if list(ordered_chunk_ids) != expected_order:
            raise ValueError("orderedChunkIds 必须与冻结块计划顺序一致")
        if not isinstance(evidence_ids, list) or not all(
            isinstance(item, str) for item in evidence_ids
        ):
            raise ValueError("evidenceIds 必须是字符串数组")
        unknown_decisions = set(decision_ids) - self.decisions_by_id.keys()
        unknown_evidence = set(evidence_ids) - self.evidence_by_id.keys()
        if unknown_decisions or unknown_evidence:
            raise ValueError("review.submit 引用了不存在的 decision/evidence ID")
        if not abstain and not decision_ids:
            raise ValueError("非 abstain 提交至少需要一个 decision ID")
        if not abstain:
            selected_chunks = {
                self.decisions_by_id[item].chunk_id for item in decision_ids
            }
            required_chunks = {
                item.chunk_id for item in self._ordered_chunks() if not item.ignore
            }
            if selected_chunks != required_chunks:
                raise ValueError("非 abstain 提交必须覆盖全部非忽略块")
        self.submitted_selection = {
            "orderedChunkIds": list(ordered_chunk_ids),
            "decisionIds": list(decision_ids),
            "evidenceIds": list(evidence_ids),
            "abstain": abstain,
            "managerNotes": arguments.get("managerNotes"),
        }
        return build_evidence_envelope(
            descriptor=self._descriptor(ReviewToolCapability.SUBMIT),
            arguments=arguments,
            output=dict(self.submitted_selection),
        )

    async def build_full_image_fallback(self) -> None:
        arguments: dict[str, JsonValue] = {
            "chunks": [
                {
                    "chunkId": "full-image-fallback",
                    "chunkType": "full_image",
                    "left": 0,
                    "top": 0,
                    "width": 1.0,
                    "height": 1.0,
                    "readingOrder": 1,
                    "ignore": False,
                    "rationale": "pi_no_valid_plan",
                }
            ]
        }
        await self.plan_and_split(arguments)
        await self.recognize(
            {"chunkIds": ["full-image-fallback"], "strategy": "primary"}
        )
        await self.referee({"chunkIds": ["full-image-fallback"]})

    def apply_final_selection(
        self,
        finish_payload: dict[str, JsonValue],
    ) -> str | None:
        selection = finish_payload.get("selection")
        if isinstance(selection, dict):
            output = selection.get("output")
            if isinstance(output, dict):
                self.submitted_selection = output
        if not self.submitted_selection:
            return "pi_agent_abstained_or_missing_submit"
        if self.submitted_selection.get("abstain") is True:
            return "pi_agent_abstained"
        selected = self.submitted_selection.get("decisionIds")
        if not isinstance(selected, list) or not selected:
            return "pi_agent_invalid_final_selection"
        return None

    def fill_unfinished_decisions(self) -> None:
        for chunk in self._ordered_chunks():
            if chunk.chunk_id in self.decision_id_by_chunk:
                continue
            matrix = self.matrices_by_chunk_id.get(chunk.chunk_id)
            decision_id = f"decision_unfinished_{chunk.chunk_id}"
            self.decision_id_by_chunk[chunk.chunk_id] = decision_id
            self.decisions_by_id[decision_id] = ChunkDecisionOutcome(
                chunk_id=chunk.chunk_id,
                chunk_type=chunk.chunk_type,
                recognized_text="",
                confidence=0.0,
                decision_reason="pi_agent_unfinished_chunk_requires_review",
                selected_provider_name=None,
                bounding_box=chunk.bounding_box,
                reading_order=chunk.reading_order,
                ignore=chunk.ignore,
                provider_results=matrix.provider_results if matrix else [],
            )

    def build_execution(
        self,
        *,
        runtime_artifacts: list[AgentRuntimeArtifact],
        force_review_reason: str | None,
    ) -> BlockAgentExecution:
        assert self.block_plan is not None
        ordered = self._ordered_chunks()
        selected_ids = None
        if self.submitted_selection:
            raw = self.submitted_selection.get("decisionIds")
            if isinstance(raw, list):
                selected_ids = {str(item) for item in raw}
        decisions = [
            self.decisions_by_id[self.decision_id_by_chunk[chunk.chunk_id]]
            for chunk in ordered
            if selected_ids is None
            or self.decision_id_by_chunk[chunk.chunk_id] in selected_ids
            or force_review_reason is not None
        ]
        return BlockAgentExecution(
            block_plan=self.block_plan,
            split_chunks=ordered,
            chunk_matrices=[
                self.matrices_by_chunk_id[item.chunk_id]
                for item in ordered
                if item.chunk_id in self.matrices_by_chunk_id
            ],
            decisions=decisions,
            manager_notes=(
                str(self.submitted_selection.get("managerNotes"))
                if self.submitted_selection
                and self.submitted_selection.get("managerNotes")
                else None
            ),
            stage_metrics=self.stage_metrics,
            runtime_artifacts=runtime_artifacts,
            force_review_reason=force_review_reason,
        )

    def _require_chunk(self, value: JsonValue) -> SplitChunkArtifact:
        if not isinstance(value, str) or value not in self.split_chunks_by_id:
            raise ValueError(f"未知 chunkId: {value}")
        return self.split_chunks_by_id[value]

    def _resolve_chunk_ids(self, value: JsonValue) -> list[str]:
        if value is None:
            return [item.chunk_id for item in self._ordered_chunks()]
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError("chunkIds 必须是字符串数组")
        for item in value:
            self._require_chunk(item)
        return list(value)

    def _ordered_chunks(self) -> list[SplitChunkArtifact]:
        return sorted(
            self.split_chunks_by_id.values(),
            key=lambda item: item.reading_order,
        )

    @staticmethod
    def _descriptor(capability: ReviewToolCapability) -> ReviewToolDescriptor:
        implementations = {
            ReviewToolCapability.PLAN_AND_SPLIT: (
                "python-pillow-lossless",
                False,
            ),
            ReviewToolCapability.INSPECT: ("python-preview", False),
            ReviewToolCapability.RECOGNIZE: (
                "python-provider-fanout",
                True,
            ),
            ReviewToolCapability.REFEREE: ("python-chunk-decision", True),
            ReviewToolCapability.SUBMIT: ("python-evidence-validator", False),
        }
        implementation_id, provider_backed = implementations[capability]
        return ReviewToolDescriptor(
            capability=capability,
            implementation_id=implementation_id,
            implementation_version="1.0.0",
            certified=True,
            agent_selectable=True,
            provider_backed=provider_backed,
        )


def _parse_planned_chunk(value: JsonValue) -> PlannedChunk:
    if not isinstance(value, dict):
        raise ValueError("chunk 必须是对象")
    try:
        return PlannedChunk(
            chunk_id=str(value["chunkId"]),
            chunk_type=str(value["chunkType"]),
            bounding_box=BoundingBox(
                left=float(value["left"]),
                top=float(value["top"]),
                width=float(value["width"]),
                height=float(value["height"]),
            ),
            reading_order=int(value["readingOrder"]),
            duplicate_group=str(value["duplicateGroup"])
            if value.get("duplicateGroup")
            else None,
            ignore=bool(value.get("ignore", False)),
            rationale=str(value.get("rationale", "")),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("chunk 计划字段不完整") from error


def _build_preview(image_bytes: bytes) -> tuple[bytes, int, int]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="PNG")
    content = output.getvalue()
    if len(content) > 16 * 1024 * 1024:
        raise ValueError("Pi 预览图片超过 16 MiB")
    return content, image.width, image.height


def _evidence_to_wire(evidence: EvidenceEnvelope) -> dict[str, JsonValue]:
    payload = asdict(evidence)
    payload["capability"] = evidence.capability.value
    return {
        "artifactId": payload["artifact_id"],
        "capability": payload["capability"],
        "implementationId": payload["implementation_id"],
        "implementationVersion": payload["implementation_version"],
        "inputDigest": payload["input_digest"],
        "outputDigest": payload["output_digest"],
        "confidence": payload["confidence"],
        "providerRequestId": payload["provider_request_id"],
        "diagnostics": payload["diagnostics"],
        "tokenUsage": payload["token_usage"],
        "output": payload["output"],
    }


def _plan_schema() -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": {
            "chunks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "chunkId": {"type": "string"},
                        "chunkType": {"type": "string"},
                        "left": {"type": "number"},
                        "top": {"type": "number"},
                        "width": {"type": "number"},
                        "height": {"type": "number"},
                        "readingOrder": {"type": "integer"},
                        "duplicateGroup": {
                            "anyOf": [{"type": "string"}, {"type": "null"}]
                        },
                        "ignore": {"type": "boolean"},
                        "rationale": {"type": "string"},
                    },
                    "required": [
                        "chunkId",
                        "chunkType",
                        "left",
                        "top",
                        "width",
                        "height",
                        "readingOrder",
                        "ignore",
                        "rationale",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["chunks"],
        "additionalProperties": False,
    }


def _chunk_ids_schema(*, single: bool) -> dict[str, JsonValue]:
    name = "chunkId" if single else "chunkIds"
    schema: dict[str, JsonValue] = (
        {"type": "string"}
        if single
        else {"type": "array", "items": {"type": "string"}}
    )
    return {
        "type": "object",
        "properties": {name: schema},
        "required": [name],
        "additionalProperties": False,
    }


def _recognize_schema() -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": {
            "chunkIds": {"type": "array", "items": {"type": "string"}},
            "strategy": {"type": "string", "enum": ["primary", "cascade"]},
        },
        "required": ["chunkIds", "strategy"],
        "additionalProperties": False,
    }


def _submit_schema() -> dict[str, JsonValue]:
    return {
        "type": "object",
        "properties": {
            "decisionIds": {"type": "array", "items": {"type": "string"}},
            "orderedChunkIds": {
                "type": "array",
                "items": {"type": "string"},
            },
            "evidenceIds": {"type": "array", "items": {"type": "string"}},
            "abstain": {"type": "boolean"},
            "managerNotes": {
                "anyOf": [{"type": "string"}, {"type": "null"}]
            },
        },
        "required": [
            "orderedChunkIds",
            "decisionIds",
            "evidenceIds",
            "abstain",
        ],
        "additionalProperties": False,
    }
