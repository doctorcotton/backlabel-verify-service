from __future__ import annotations

import json
import os
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from backlabel_verify_service.application.chunk_decision_service import ChunkDecisionService
from backlabel_verify_service.observability.langsmith_tracing import bind_run_metadata, traceable_stage
from backlabel_verify_service.application.models import (
    BlockAgentExecution,
    BlockPlan,
    ChunkOcrMatrix,
    PlannedChunk,
    PromptManifestEntry,
    ProviderRegionOcrResult,
    SplitChunkArtifact,
    VisionModelRequest,
)
from backlabel_verify_service.application.ports import (
    ArtifactContentStore,
    BlockSplitExecutor,
    PromptRegistry,
    TaskLogManager,
    VisionModelClient,
)
from backlabel_verify_service.application.provider_fanout_service import ProviderFanoutService
from backlabel_verify_service.application.provider_ocr_policy import parse_provider_ocr_output
from backlabel_verify_service.domain.models import BoundingBox
from backlabel_verify_service.domain.verification import normalize_text


class _PlannedChunkPayload(BaseModel):
    chunk_id: str = Field(alias="chunkId")
    chunk_type: str = Field(alias="chunkType")
    left: float
    top: float
    width: float
    height: float
    reading_order: int = Field(alias="readingOrder")
    duplicate_group: str | None = Field(default=None, alias="duplicateGroup")
    ignore: bool = False
    rationale: str


class _SplitChunkPayload(BaseModel):
    chunk_id: str = Field(alias="chunkId")
    chunk_type: str = Field(alias="chunkType")
    width: int
    height: int
    ignore: bool
    reading_order: int = Field(alias="readingOrder")


class _SplitBlocksToolOutput(BaseModel):
    chunks: list[_SplitChunkPayload]


class _ProviderResultPayload(BaseModel):
    provider_name: str = Field(alias="providerName")
    text: str
    confidence: float
    rationale: str
    error_message: str | None = Field(default=None, alias="errorMessage")


class _ParallelBlockOcrChunkPayload(BaseModel):
    chunk_id: str = Field(alias="chunkId")
    provider_results: list[_ProviderResultPayload] = Field(alias="providerResults")


class _ParallelBlockOcrToolOutput(BaseModel):
    chunks: list[_ParallelBlockOcrChunkPayload]


class _RefereeChunkPayload(BaseModel):
    chunk_id: str = Field(alias="chunkId")
    final_text: str = Field(alias="finalText")
    confidence: float
    rationale: str
    selected_provider_name: str | None = Field(default=None, alias="selectedProviderName")
    disagreeing_providers: list[str] = Field(default_factory=list, alias="disagreeingProviders")


class _RefereeBlocksToolOutput(BaseModel):
    chunks: list[_RefereeChunkPayload]


class _BlockManagerAgentOutput(BaseModel):
    manager_notes: str | None = Field(default=None, alias="managerNotes")


class _ChunkRefereeAgentOutput(BaseModel):
    final_text: str = Field(alias="finalText")
    confidence: float
    rationale: str
    selected_provider_name: str | None = Field(default=None, alias="selectedProviderName")
    disagreeing_providers: list[str] = Field(default_factory=list, alias="disagreeingProviders")


@dataclass(slots=True, frozen=True)
class _AgentModelConfig:
    api_key: str
    base_url: str
    model: str
    api_mode: str
    timeout_seconds: float


class BlockAgentRuntimeFactory:
    def __init__(self, prompt_registry: PromptRegistry) -> None:
        self._prompt_registry = prompt_registry

    def build_referee_gateway(self) -> "OpenAiAgentsChunkRefereeGateway":
        return OpenAiAgentsChunkRefereeGateway(
            prompt_registry=self._prompt_registry,
            model_config=self._resolve_model_config("AGENT_REFEREE", fallback_prefix="AGENT_MANAGER"),
        )

    def build_block_workflow_runtime(
        self,
        *,
        block_split_executor: BlockSplitExecutor,
        artifact_content_store: ArtifactContentStore,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        chunk_decision_service: ChunkDecisionService,
    ) -> "OpenAiAgentsBlockWorkflowRuntime":
        return OpenAiAgentsBlockWorkflowRuntime(
            prompt_registry=self._prompt_registry,
            model_config=self._resolve_model_config("AGENT_MANAGER"),
            block_split_executor=block_split_executor,
            artifact_content_store=artifact_content_store,
            providers=providers,
            provider_fanout_service=provider_fanout_service,
            chunk_decision_service=chunk_decision_service,
        )

    def _resolve_model_config(self, prefix: str, fallback_prefix: str | None = None) -> _AgentModelConfig:
        def _read(name: str) -> str:
            value = os.getenv(f"{prefix}_{name}", "").strip()
            if value:
                return value
            if fallback_prefix is not None:
                fallback = os.getenv(f"{fallback_prefix}_{name}", "").strip()
                if fallback:
                    return fallback
            return os.getenv(f"OPENAI_{name}", "").strip()

        raw_timeout = _read("TIMEOUT_SECONDS")
        try:
            timeout_seconds = float(raw_timeout or "60")
        except ValueError:
            timeout_seconds = 60.0
        return _AgentModelConfig(
            api_key=_read("API_KEY"),
            base_url=_read("BASE_URL") or "https://api.openai.com/v1",
            model=_read("MODEL") or "gpt-5.5",
            api_mode=_read("API_MODE") or "responses",
            timeout_seconds=timeout_seconds,
        )


class OpenAiAgentsChunkRefereeGateway:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: _AgentModelConfig,
    ) -> None:
        self._prompt_registry = prompt_registry
        self._model_config = model_config

    @traceable_stage("block_referee_decide", run_type="llm")
    async def decide(
        self,
        *,
        chunk: SplitChunkArtifact,
        provider_results: list[ProviderRegionOcrResult],
        trace_id: str,
    ):
        bind_run_metadata(trace_id=trace_id, chunk_id=chunk.chunk_id, chunk_type=chunk.chunk_type)
        Agent, Runner, ModelSettings = self._import_agents()
        agent = Agent(
            name="Block Referee Agent",
            instructions=self._prompt_registry.render("block_referee"),
            model=self._build_model(),
            model_settings=ModelSettings(
                parallel_tool_calls=False,
                metadata={
                    "task_trace_id": trace_id,
                    "agent_role": "block_referee",
                    "chunk_id": chunk.chunk_id,
                },
            ),
            output_type=_ChunkRefereeAgentOutput,
        )
        payload = {
            "chunkId": chunk.chunk_id,
            "chunkType": chunk.chunk_type,
            "providerResults": [
                {
                    "providerName": result.provider_name,
                    "text": result.text,
                    "confidence": result.confidence,
                    "rationale": result.rationale,
                    "errorMessage": result.error_message,
                }
                for result in provider_results
            ],
        }
        result = await Runner.run(agent, json.dumps(payload, ensure_ascii=False), max_turns=4)
        output = result.final_output
        if not isinstance(output, _ChunkRefereeAgentOutput):
            raise RuntimeError("block_referee 输出类型不合法")
        from backlabel_verify_service.application.models import ChunkRefereeDecision

        return ChunkRefereeDecision(
            final_text=output.final_text,
            confidence=output.confidence,
            rationale=output.rationale,
            selected_provider_name=output.selected_provider_name,
            disagreeing_providers=list(output.disagreeing_providers),
        )

    def _build_model(self) -> Any:
        return _build_agents_model(self._model_config)

    def _import_agents(self) -> tuple[Any, Any, Any]:
        try:
            from agents import Agent, ModelSettings, Runner
        except ImportError as error:
            raise RuntimeError("缺少 openai-agents 依赖，无法启用 block_referee") from error
        return Agent, Runner, ModelSettings


class OpenAiAgentsBlockWorkflowRuntime:
    def __init__(
        self,
        *,
        prompt_registry: PromptRegistry,
        model_config: _AgentModelConfig,
        block_split_executor: BlockSplitExecutor,
        artifact_content_store: ArtifactContentStore,
        providers: list[VisionModelClient],
        provider_fanout_service: ProviderFanoutService,
        chunk_decision_service: ChunkDecisionService,
    ) -> None:
        self._prompt_registry = prompt_registry
        self._model_config = model_config
        self._block_split_executor = block_split_executor
        self._artifact_content_store = artifact_content_store
        self._providers = list(providers)
        self._provider_fanout_service = provider_fanout_service
        self._chunk_decision_service = chunk_decision_service

    @traceable_stage("block_run", run_type="chain")
    async def run_document(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        task_id: str,
        trace_id: str,
        debug: bool,
        task_log_manager: TaskLogManager | None = None,
    ) -> BlockAgentExecution:
        bind_run_metadata(trace_id=trace_id, task_id=task_id, image_mime_type=image_mime_type)
        del debug
        Agent, Runner, ModelSettings, function_tool = self._import_agents()
        plan_holder: dict[str, BlockPlan | None] = {"plan": None}
        split_chunks_by_id: dict[str, SplitChunkArtifact] = {}
        matrices_by_chunk_id: dict[str, ChunkOcrMatrix] = {}
        decisions_by_chunk_id: dict[str, object] = {}
        stage_metric_payloads: list[dict[str, object]] = []
        planning_started_at = perf_counter()

        @function_tool
        async def split_blocks(chunks: list[_PlannedChunkPayload]) -> _SplitBlocksToolOutput:
            plan_metric_ms = (perf_counter() - planning_started_at) * 1000
            stage_metric_payloads.append(
                self._metric_payload(
                    stage_name="page_layout_plan",
                    provider_name="block-manager-agent",
                    status="succeeded",
                    duration_ms=plan_metric_ms,
                )
            )
            planned_chunks = [
                PlannedChunk(
                    chunk_id=item.chunk_id,
                    chunk_type=item.chunk_type,
                    bounding_box=BoundingBox(left=item.left, top=item.top, width=item.width, height=item.height),
                    reading_order=item.reading_order,
                    duplicate_group=item.duplicate_group,
                    ignore=item.ignore,
                    rationale=item.rationale,
                )
                for item in chunks
            ]
            block_plan = BlockPlan(chunks=planned_chunks)
            plan_holder["plan"] = block_plan
            if task_log_manager is not None:
                task_log_manager.record(
                    stage_name="page_layout_plan",
                    event_name="chunk_plan_created",
                    status="succeeded",
                    payload={
                        "chunkCount": len(planned_chunks),
                        "chunks": [
                            {
                                "chunkId": chunk.chunk_id,
                                "chunkType": chunk.chunk_type,
                                "readingOrder": chunk.reading_order,
                                "ignore": chunk.ignore,
                            }
                            for chunk in planned_chunks
                        ],
                    },
                )
            split_started_at = perf_counter()
            split_chunks = await self._block_split_executor.split(
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                block_plan=block_plan,
                task_id=task_id,
                trace_id=trace_id,
            )
            stage_metric_payloads.append(
                self._metric_payload(
                    stage_name="block_split_execute",
                    provider_name=self._block_split_executor.provider_name,
                    status="succeeded",
                    duration_ms=(perf_counter() - split_started_at) * 1000,
                )
            )
            for chunk in split_chunks:
                split_chunks_by_id[chunk.chunk_id] = chunk
            if task_log_manager is not None:
                task_log_manager.record(
                    stage_name="block_split_execute",
                    event_name="chunk_split_finished",
                    status="succeeded",
                    payload={
                        "chunkCount": len(split_chunks),
                        "chunks": [
                            {
                                "chunkId": chunk.chunk_id,
                                "chunkType": chunk.chunk_type,
                                "width": chunk.width,
                                "height": chunk.height,
                                "ignore": chunk.ignore,
                            }
                            for chunk in split_chunks
                        ],
                    },
                )
            return _SplitBlocksToolOutput(
                chunks=[
                    _SplitChunkPayload(
                        chunkId=chunk.chunk_id,
                        chunkType=chunk.chunk_type,
                        width=chunk.width,
                        height=chunk.height,
                        ignore=chunk.ignore,
                        readingOrder=chunk.reading_order,
                    )
                    for chunk in split_chunks
                ]
            )

        async def parallel_block_ocr(chunk_ids: list[str]) -> _ParallelBlockOcrToolOutput:
            if not split_chunks_by_id:
                raise RuntimeError("必须先调用 split_blocks 生成块图")
            selected_chunk_ids = chunk_ids or [chunk.chunk_id for chunk in sorted(split_chunks_by_id.values(), key=lambda item: item.reading_order)]
            payloads: list[_ParallelBlockOcrChunkPayload] = []
            for chunk_id in selected_chunk_ids:
                matrix = matrices_by_chunk_id.get(chunk_id)
                if matrix is None:
                    matrix = await self._build_chunk_matrix(
                        chunk=split_chunks_by_id[chunk_id],
                        stage_metric_payloads=stage_metric_payloads,
                        task_log_manager=task_log_manager,
                    )
                    matrices_by_chunk_id[chunk_id] = matrix
                payloads.append(
                    _ParallelBlockOcrChunkPayload(
                        chunkId=chunk_id,
                        providerResults=[
                            _ProviderResultPayload(
                                providerName=result.provider_name,
                                text=result.text,
                                confidence=result.confidence,
                                rationale=result.rationale,
                                errorMessage=result.error_message,
                            )
                            for result in matrix.provider_results
                        ],
                    )
                )
            return _ParallelBlockOcrToolOutput(chunks=payloads)

        async def referee_blocks(chunk_ids: list[str] | None = None) -> _RefereeBlocksToolOutput:
            if not matrices_by_chunk_id:
                await parallel_block_ocr([])
            selected_chunk_ids = chunk_ids or [chunk.chunk_id for chunk in sorted(split_chunks_by_id.values(), key=lambda item: item.reading_order)]
            payloads: list[_RefereeChunkPayload] = []
            for chunk_id in selected_chunk_ids:
                if chunk_id in decisions_by_chunk_id:
                    decision = decisions_by_chunk_id[chunk_id]
                else:
                    started_at = perf_counter()
                    decision = await self._chunk_decision_service.decide(
                        matrix=matrices_by_chunk_id[chunk_id],
                        trace_id=trace_id,
                    )
                    decisions_by_chunk_id[chunk_id] = decision
                    stage_metric_payloads.append(
                        self._metric_payload(
                            stage_name="block_referee_decision",
                            provider_name="block-referee",
                            status="succeeded",
                            duration_ms=(perf_counter() - started_at) * 1000,
                            block_id=chunk_id,
                        )
                    )
                    if task_log_manager is not None:
                        task_log_manager.record(
                            stage_name="block_referee_decision",
                            event_name="chunk_refereed",
                            status="succeeded",
                            chunk_id=chunk_id,
                            provider_name=decision.selected_provider_name,
                            payload={
                                "chunkType": decision.chunk_type,
                                "recognizedTextLength": len(decision.recognized_text),
                                "disagreeingProviders": decision.disagreeing_providers,
                            },
                        )
                payloads.append(
                    _RefereeChunkPayload(
                        chunkId=chunk_id,
                        finalText=decision.recognized_text,
                        confidence=decision.confidence,
                        rationale=decision.decision_reason,
                        selectedProviderName=decision.selected_provider_name,
                        disagreeingProviders=list(decision.disagreeing_providers),
                    )
                )
            return _RefereeBlocksToolOutput(chunks=payloads)

        manager_agent = Agent(
            name="Block Manager Agent",
            instructions=self._prompt_registry.render("block_agent_manager"),
            model=self._build_model(),
            model_settings=ModelSettings(
                parallel_tool_calls=False,
                metadata={
                    "task_trace_id": trace_id,
                    "agent_role": "block_manager",
                },
            ),
            tools=[split_blocks],
            output_type=_BlockManagerAgentOutput,
        )
        manager_result = await Runner.run(
            manager_agent,
            "请为当前整张包装图规划矩形文本块，并立即调用切块工具输出标准化块结果。",
            max_turns=8,
        )
        manager_output = manager_result.final_output
        if plan_holder["plan"] is None:
            raise RuntimeError("block manager 未生成块计划")
        if split_chunks_by_id:
            ordered_chunk_ids = [
                chunk.chunk_id
                for chunk in sorted(split_chunks_by_id.values(), key=lambda item: item.reading_order)
            ]
            await parallel_block_ocr(ordered_chunk_ids)
            await referee_blocks(ordered_chunk_ids)
        return BlockAgentExecution(
            block_plan=plan_holder["plan"],
            split_chunks=sorted(split_chunks_by_id.values(), key=lambda item: item.reading_order),
            chunk_matrices=[matrices_by_chunk_id[item.chunk_id] for item in sorted(split_chunks_by_id.values(), key=lambda chunk: chunk.reading_order) if item.chunk_id in matrices_by_chunk_id],
            decisions=[decisions_by_chunk_id[item.chunk_id] for item in sorted(split_chunks_by_id.values(), key=lambda chunk: chunk.reading_order) if item.chunk_id in decisions_by_chunk_id],
            manager_notes=manager_output.manager_notes if isinstance(manager_output, _BlockManagerAgentOutput) else None,
            stage_metric_payloads=stage_metric_payloads,
        )

    async def _build_chunk_matrix(
        self,
        *,
        chunk: SplitChunkArtifact,
        stage_metric_payloads: list[dict[str, object]],
        task_log_manager: TaskLogManager | None,
    ) -> ChunkOcrMatrix:
        if chunk.ignore:
            if task_log_manager is not None:
                task_log_manager.record(
                    stage_name="block_region_ocr",
                    event_name="chunk_ocr_skipped",
                    status="skipped",
                    chunk_id=chunk.chunk_id,
                    payload={"reason": "ignored_chunk", "chunkType": chunk.chunk_type},
                )
            return ChunkOcrMatrix(chunk=chunk, provider_results=[])
        request = VisionModelRequest(
            system_prompt=self._prompt_registry.render("block_region_ocr"),
            user_prompt=(
                f"块 id：{chunk.chunk_id}\n"
                f"块类型：{chunk.chunk_type}\n"
                "请返回该块图里的最终文字。"
            ),
            image_bytes=await self._load_chunk_image_bytes(chunk),
            image_mime_type=chunk.image_mime_type,
            json_schema_name="block_region_ocr",
            json_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["text", "confidence", "rationale"],
                "additionalProperties": False,
            },
        )
        responses, metrics = await self._provider_fanout_service.execute(
            providers=self._providers,
            request=request,
            stage_name="block_region_ocr",
            block_id=chunk.chunk_id,
        )
        stage_metric_payloads.extend(
            [
                self._metric_payload(
                    stage_name=metric.stage_name,
                    provider_name=metric.provider_name,
                    status=metric.status,
                    duration_ms=metric.duration_ms,
                    block_id=metric.block_id,
                    round_index=metric.round_index,
                )
                for metric in metrics
            ]
        )
        provider_results: list[ProviderRegionOcrResult] = []
        for response in responses:
            if response.error_message is not None:
                provider_results.append(
                    ProviderRegionOcrResult(
                        provider_name=response.provider_name,
                        text="",
                        confidence=0.0,
                        rationale="provider_failed",
                        normalized_text="",
                        error_message=response.error_message,
                        provider_tier=getattr(response, "provider_tier", "unknown"),
                        circuit_state=getattr(response, "circuit_state", "unavailable"),
                        provider_inflight=getattr(response, "inflight", 0),
                        provider_wait_timeout_count=getattr(response, "wait_timeout_count", 0),
                        provider_wait_ms=getattr(response, "wait_ms", 0.0),
                    )
                )
                continue
            payload = parse_provider_ocr_output(response.output_text or "")
            provider_results.append(
                ProviderRegionOcrResult(
                    provider_name=response.provider_name,
                    text=payload.text,
                    confidence=payload.confidence,
                    rationale=payload.rationale,
                    normalized_text=normalize_text(payload.text),
                    provider_tier=getattr(response, "provider_tier", "unknown"),
                    circuit_state=getattr(response, "circuit_state", "unavailable"),
                    provider_inflight=getattr(response, "inflight", 0),
                    provider_wait_timeout_count=getattr(response, "wait_timeout_count", 0),
                    provider_wait_ms=getattr(response, "wait_ms", 0.0),
                )
            )
        if task_log_manager is not None:
            task_log_manager.record(
                stage_name="block_region_ocr",
                event_name="chunk_ocr_finished",
                status="succeeded",
                chunk_id=chunk.chunk_id,
                payload={
                    "chunkType": chunk.chunk_type,
                    "providerCount": len(provider_results),
                    "providers": [
                        {
                            "providerName": result.provider_name,
                            "confidence": result.confidence,
                            "textLength": len(result.text),
                            "errorMessage": result.error_message,
                            "tier": result.provider_tier,
                            "circuitState": result.circuit_state,
                            "inflight": result.provider_inflight,
                            "waitTimeoutCount": result.provider_wait_timeout_count,
                            "waitMs": result.provider_wait_ms,
                        }
                        for result in provider_results
                    ],
                },
            )
        return ChunkOcrMatrix(chunk=chunk, provider_results=provider_results)

    async def _load_chunk_image_bytes(self, chunk: SplitChunkArtifact) -> bytes:
        if chunk.image_bytes is not None:
            return chunk.image_bytes
        if chunk.storage_pointer is None:
            raise RuntimeError(f"chunk image missing for {chunk.chunk_id}")
        content = await self._artifact_content_store.get_bytes(chunk.storage_pointer.storage_key)
        if content is None:
            raise RuntimeError(f"chunk artifact content missing for {chunk.chunk_id}")
        return content

    def _metric_payload(
        self,
        *,
        stage_name: str,
        provider_name: str,
        status: str,
        duration_ms: float,
        block_id: str | None = None,
        round_index: int | None = None,
    ) -> dict[str, object]:
        return {
            "stage_name": stage_name,
            "provider_name": provider_name,
            "status": status,
            "duration_ms": duration_ms,
            "block_id": block_id,
            "round_index": round_index,
        }

    def _build_model(self) -> Any:
        return _build_agents_model(self._model_config)

    def _import_agents(self) -> tuple[Any, Any, Any, Any]:
        try:
            from agents import Agent, ModelSettings, Runner, function_tool
        except ImportError as error:
            raise RuntimeError("缺少 openai-agents 依赖，无法启用 block_manager") from error
        return Agent, Runner, ModelSettings, function_tool


def _build_agents_model(model_config: _AgentModelConfig) -> Any:
    if not model_config.api_key:
        raise RuntimeError("缺少 AGENT_MANAGER_API_KEY / AGENT_REFEREE_API_KEY / OPENAI_API_KEY，无法启用 Agents SDK")
    try:
        from openai import AsyncOpenAI
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
        from agents.models.openai_responses import OpenAIResponsesModel
    except ImportError as error:
        raise RuntimeError("缺少 openai 或 openai-agents 依赖") from error

    client = AsyncOpenAI(
        api_key=model_config.api_key,
        base_url=model_config.base_url,
        timeout=model_config.timeout_seconds,
    )
    if model_config.api_mode == "chat_completions":
        return OpenAIChatCompletionsModel(model=model_config.model, openai_client=client)
    return OpenAIResponsesModel(model=model_config.model, openai_client=client)
