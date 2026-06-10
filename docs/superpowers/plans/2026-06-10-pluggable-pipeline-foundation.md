# Pluggable Pipeline Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把当前 mock 演示服务收敛成可持续演进的多引擎可插拔核对平台基础版，先做清晰分层、统一端口、统一任务/报告/错误模型，再替换真实 provider。

**Architecture:** 保留 `presentation -> application -> domain -> data` 的单向依赖。`presentation` 只做 HTTP 契约和序列化，`application` 负责任务编排与端口调用，`domain` 只负责统一比对和业务结论，`data` 提供 mock provider、内存仓储和 artifact 存储实现。先把“同一套任务模型 + 同一套 pipeline runner 接口 + 同一套 artifact/error/report 输出”做实，再上真实 OCR/VLM/LLM。

**Tech Stack:** Python 3.12+, FastAPI, Pydantic v2, dataclasses, pytest, httpx

---

## 当前结论

当前仓库已完成一次有效的 Phase 0 spike：

- 已有统一入口与异步任务接口：`POST /api/v1/verify`、`GET /api/v1/tasks/{taskId}`、`GET /api/v1/tasks/{taskId}/artifacts`、`GET /api/v1/pipelines`、`POST /api/v1/benchmarks/verify`
- 已有统一领域结论：`PASS | FAIL | REVIEW`
- 已有三条 mock pipeline：`ocr_only | vlm_only | ocr_then_llm`
- 已有基本测试，`uv run pytest` 当前通过

但它还没有完成首版平台化目标，主要缺口是：

- `application.service` 同时承担了任务编排、标准字段真相源、pipeline 实现、artifact 组织，边界没有拆开
- provider adapter 还没有抽象成端口，真实 OCR/VLM/LLM 无法平滑接入
- 任务与报告类型缺少 `createdAt / finishedAt / artifacts index / error model / evidence bbox`
- `traceId` 只有生成，没有结构化日志、耗时、指标汇总
- artifact 现在直接回传 `content`，还不是“索引 + 地址 + 摘要”的统一格式

## 文件结构

### 需要创建

- `src/backlabel_verify_service/application/ports.py`
- `src/backlabel_verify_service/application/use_cases.py`
- `src/backlabel_verify_service/application/pipeline_registry.py`
- `src/backlabel_verify_service/data/task_repository.py`
- `src/backlabel_verify_service/data/expected_field_provider.py`
- `src/backlabel_verify_service/data/pipeline_runners.py`
- `src/backlabel_verify_service/data/artifact_store.py`
- `src/backlabel_verify_service/observability/tracing.py`
- `src/backlabel_verify_service/presentation/schemas.py`
- `tests/application/test_use_cases.py`
- `tests/domain/test_verification_kernel.py`
- `tests/presentation/test_task_api.py`

### 需要修改

- `src/backlabel_verify_service/domain/models.py`
- `src/backlabel_verify_service/domain/verification.py`
- `src/backlabel_verify_service/presentation/api.py`
- `src/backlabel_verify_service/app.py`
- `README.md`

## Task 1: 锁定统一任务模型与 API 契约

**Files:**
- Create: `src/backlabel_verify_service/presentation/schemas.py`
- Modify: `src/backlabel_verify_service/domain/models.py`
- Modify: `src/backlabel_verify_service/presentation/api.py`
- Test: `tests/presentation/test_task_api.py`

- [ ] **Step 1: 先写失败的 API 契约测试**

```python
from httpx import ASGITransport, AsyncClient

from backlabel_verify_service.app import app


async def test_get_task_response_contains_timestamps_and_artifact_index() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/verify",
            data={
                "documentId": "doc-pass",
                "pipelineProfile": "ocr_only",
                "debug": "true",
            },
            files={"file": ("label.png", b"fake-image", "image/png")},
        )
        assert response.status_code == 202
        task_id = response.json()["taskId"]

        task_response = await client.get(f"/api/v1/tasks/{task_id}")
        payload = task_response.json()

        assert "createdAt" in payload
        assert "finishedAt" in payload
        assert "artifacts" in payload["report"]
        assert "error" in payload
```

- [ ] **Step 2: 运行测试，确认当前契约还没满足**

Run: `uv run pytest tests/presentation/test_task_api.py::test_get_task_response_contains_timestamps_and_artifact_index -v`

Expected: FAIL，提示缺少 `createdAt`、`finishedAt` 或 `artifacts`

- [ ] **Step 3: 在领域模型补齐统一对象**

```python
@dataclass(slots=True)
class BoundingBox:
    left: float
    top: float
    width: float
    height: float


@dataclass(slots=True)
class ArtifactReference:
    artifact_id: str
    stage_name: str
    provider_name: str
    content_type: str
    storage_uri: str
    summary: dict[str, object]


@dataclass(slots=True)
class VerificationError:
    code: str
    message: str
    retryable: bool


@dataclass(slots=True)
class CanonicalExtractionItem:
    field_key: str
    text: str
    confidence: float
    provider_name: str
    pipeline_profile: PipelineProfile
    evidence_bbox: BoundingBox | None = None
    source_stage: str = "unknown"
    ocr_raw_text: str | None = None
    llm_corrected_text: str | None = None
```

- [ ] **Step 4: 在 `presentation/schemas.py` 固定响应 DTO，并在 API 中统一序列化**

```python
from pydantic import BaseModel


class ArtifactReferencePayload(BaseModel):
    artifactId: str
    stageName: str
    providerName: str
    contentType: str
    storageUri: str
    summary: dict[str, object]


class TaskPayload(BaseModel):
    taskId: str
    traceId: str
    documentId: str
    pipelineProfile: str
    status: str
    createdAt: str
    finishedAt: str | None
    error: dict[str, object] | None = None
    report: dict[str, object] | None = None
```

- [ ] **Step 5: 重新运行 API 测试**

Run: `uv run pytest tests/presentation/test_task_api.py -v`

Expected: PASS

- [ ] **Step 6: 提交**

```bash
git add src/backlabel_verify_service/domain/models.py src/backlabel_verify_service/presentation/api.py src/backlabel_verify_service/presentation/schemas.py tests/presentation/test_task_api.py
git commit -m "feat: lock task and report api contracts"
```

## Task 2: 把 application 编排从 mock 细节中拆出来

**Files:**
- Create: `src/backlabel_verify_service/application/ports.py`
- Create: `src/backlabel_verify_service/application/use_cases.py`
- Modify: `src/backlabel_verify_service/app.py`
- Modify: `src/backlabel_verify_service/presentation/api.py`
- Test: `tests/application/test_use_cases.py`

- [ ] **Step 1: 先写 use case 边界测试**

```python
from backlabel_verify_service.application.use_cases import VerifyDocumentUseCase
from backlabel_verify_service.domain.models import PipelineProfile


async def test_verify_use_case_uses_ports_in_order(
    task_repository,
    expected_field_provider,
    pipeline_registry,
    artifact_store,
    tracing_recorder,
) -> None:
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=expected_field_provider,
        pipeline_registry=pipeline_registry,
        artifact_store=artifact_store,
        tracing_recorder=tracing_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_ONLY,
        template_id=None,
        debug=True,
    )

    await use_case.run(task.task_id)

    saved_task = await task_repository.get_task(task.task_id)
    assert saved_task is not None
    assert saved_task.report is not None
    assert tracing_recorder.events == ["task_submitted", "task_started", "task_finished"]
```

- [ ] **Step 2: 运行测试，确保当前服务类还不满足端口化要求**

Run: `uv run pytest tests/application/test_use_cases.py::test_verify_use_case_uses_ports_in_order -v`

Expected: FAIL，提示 `VerifyDocumentUseCase` 或依赖端口不存在

- [ ] **Step 3: 新建 application 端口**

```python
from typing import Protocol

from backlabel_verify_service.application.models import VerificationTask
from backlabel_verify_service.domain.models import ArtifactReference, CanonicalExtractionItem, ExpectedField, PipelineProfile


class TaskRepository(Protocol):
    async def save_task(self, task: VerificationTask) -> None: ...
    async def get_task(self, task_id: str) -> VerificationTask | None: ...
    async def update_task(self, task: VerificationTask) -> None: ...
    async def list_artifacts(self, task_id: str) -> list[ArtifactReference]: ...


class ExpectedFieldProvider(Protocol):
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]: ...


class PipelineRunner(Protocol):
    profile: PipelineProfile

    async def run(self, context: "PipelineContext") -> list[CanonicalExtractionItem]: ...
```

- [ ] **Step 4: 新建 `VerifyDocumentUseCase`，把任务编排搬进去**

```python
class VerifyDocumentUseCase:
    def __init__(
        self,
        *,
        task_repository: TaskRepository,
        expected_field_provider: ExpectedFieldProvider,
        pipeline_registry: PipelineRegistry,
        artifact_store: ArtifactStore,
        tracing_recorder: TraceRecorder,
    ) -> None:
        self._task_repository = task_repository
        self._expected_field_provider = expected_field_provider
        self._pipeline_registry = pipeline_registry
        self._artifact_store = artifact_store
        self._tracing = tracing_recorder

    async def run(self, task_id: str) -> None:
        task = await self._task_repository.get_task(task_id)
        if task is None:
            return
        # 这里只做编排，不出现 mock 识别逻辑
```

- [ ] **Step 5: 在 `app.py` 组装默认依赖**

```python
def create_default_use_case() -> VerifyDocumentUseCase:
    task_repository = InMemoryTaskRepository()
    expected_field_provider = MockExpectedFieldProvider()
    artifact_store = InMemoryArtifactStore(task_repository=task_repository)
    pipeline_registry = PipelineRegistry(
        runners=[
            MockOcrOnlyRunner(),
            MockVlmOnlyRunner(),
            MockOcrThenLlmRunner(),
        ]
    )
    tracing_recorder = InMemoryTraceRecorder()
    return VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=expected_field_provider,
        pipeline_registry=pipeline_registry,
        artifact_store=artifact_store,
        tracing_recorder=tracing_recorder,
    )
```

- [ ] **Step 6: 跑应用层和接口层测试**

Run: `uv run pytest tests/application/test_use_cases.py tests/presentation/test_task_api.py -v`

Expected: PASS

- [ ] **Step 7: 提交**

```bash
git add src/backlabel_verify_service/application src/backlabel_verify_service/app.py src/backlabel_verify_service/presentation/api.py tests/application/test_use_cases.py tests/presentation/test_task_api.py
git commit -m "refactor: extract verification orchestration use case"
```

## Task 3: 抽出可插拔 pipeline runner 和 mock data 实现

**Files:**
- Create: `src/backlabel_verify_service/application/pipeline_registry.py`
- Create: `src/backlabel_verify_service/data/pipeline_runners.py`
- Create: `src/backlabel_verify_service/data/expected_field_provider.py`
- Create: `src/backlabel_verify_service/data/task_repository.py`
- Create: `src/backlabel_verify_service/data/artifact_store.py`
- Test: `tests/application/test_use_cases.py`

- [ ] **Step 1: 先写 registry 测试**

```python
from backlabel_verify_service.application.pipeline_registry import PipelineRegistry
from backlabel_verify_service.domain.models import PipelineProfile


def test_pipeline_registry_resolves_runner_by_profile(mock_runners) -> None:
    registry = PipelineRegistry(runners=mock_runners)
    runner = registry.get(PipelineProfile.VLM_ONLY)
    assert runner.profile == PipelineProfile.VLM_ONLY
```

- [ ] **Step 2: 运行测试确认 registry 未实现**

Run: `uv run pytest tests/application/test_use_cases.py::test_pipeline_registry_resolves_runner_by_profile -v`

Expected: FAIL

- [ ] **Step 3: 新建 registry 和 runner 上下文**

```python
@dataclass(slots=True)
class PipelineContext:
    task_id: str
    trace_id: str
    filename: str
    file_bytes: bytes
    document_id: str
    template_id: str | None
    debug: bool


class PipelineRegistry:
    def __init__(self, runners: list[PipelineRunner]) -> None:
        self._runners = {runner.profile: runner for runner in runners}

    def get(self, profile: PipelineProfile) -> PipelineRunner:
        return self._runners[profile]
```

- [ ] **Step 4: 把当前 `_build_extraction_items()` 改成 data 层三个 runner**

```python
class MockOcrThenLlmRunner:
    profile = PipelineProfile.OCR_THEN_LLM

    async def run(self, context: PipelineContext) -> list[CanonicalExtractionItem]:
        return [
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂糖",
                confidence=0.98,
                provider_name="mock-llm",
                pipeline_profile=self.profile,
                source_stage="llm_structuring",
                ocr_raw_text="饮用水，白砂唐",
                llm_corrected_text="饮用水，白砂糖",
            )
        ]
```

- [ ] **Step 5: 新建 mock 标准字段 provider 与内存 artifact store**

```python
class MockExpectedFieldProvider:
    async def fetch(self, document_id: str, template_id: str | None) -> list[ExpectedField]:
        mapping = {
            "doc-pass": [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
            "doc-low-confidence": [ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
        }
        return mapping[document_id]
```

- [ ] **Step 6: 跑应用层测试，确保 use case 通过 registry 调 runner**

Run: `uv run pytest tests/application/test_use_cases.py -v`

Expected: PASS

- [ ] **Step 7: 提交**

```bash
git add src/backlabel_verify_service/application/pipeline_registry.py src/backlabel_verify_service/data tests/application/test_use_cases.py
git commit -m "feat: add pluggable pipeline runners and data adapters"
```

## Task 4: 强化统一比对内核、错误模型和 artifact 索引

**Files:**
- Modify: `src/backlabel_verify_service/domain/verification.py`
- Modify: `src/backlabel_verify_service/domain/models.py`
- Modify: `src/backlabel_verify_service/presentation/api.py`
- Test: `tests/domain/test_verification_kernel.py`
- Test: `tests/presentation/test_task_api.py`

- [ ] **Step 1: 先写比对内核测试，覆盖缺字段、低置信度、证据透传**

```python
from backlabel_verify_service.domain.models import BoundingBox, CanonicalExtractionItem, ExpectedField, PipelineProfile
from backlabel_verify_service.domain.verification import compare_extractions


def test_compare_extractions_marks_missing_field_as_fail_with_empty_actual_text() -> None:
    report = compare_extractions(
        expected_fields=[ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
        extraction_items=[],
        pipeline_profile=PipelineProfile.OCR_ONLY,
    )
    assert report.status == "FAIL"
    assert report.items[0].actual_text == ""


def test_compare_extractions_keeps_evidence_bbox() -> None:
    report = compare_extractions(
        expected_fields=[ExpectedField(field_key="ingredients", expected_text="饮用水，白砂糖")],
        extraction_items=[
            CanonicalExtractionItem(
                field_key="ingredients",
                text="饮用水，白砂唐",
                confidence=0.42,
                provider_name="mock-vlm",
                pipeline_profile=PipelineProfile.VLM_ONLY,
                evidence_bbox=BoundingBox(left=10, top=20, width=50, height=12),
            )
        ],
        pipeline_profile=PipelineProfile.VLM_ONLY,
    )
    assert report.items[0].evidence is not None
    assert report.items[0].evidence.bounding_box is not None
```

- [ ] **Step 2: 运行测试确认当前证据结构不够**

Run: `uv run pytest tests/domain/test_verification_kernel.py -v`

Expected: FAIL，提示 `bounding_box` 或缺字段逻辑未覆盖

- [ ] **Step 3: 扩展领域证据与统一错误对象**

```python
@dataclass(slots=True)
class VerificationEvidence:
    provider_name: str
    confidence: float
    pipeline_profile: PipelineProfile
    source_stage: str
    bounding_box: BoundingBox | None = None


@dataclass(slots=True)
class VerificationTaskError:
    code: str
    message: str
    retryable: bool
    provider_name: str | None = None
```

- [ ] **Step 4: 在比对内核中只根据统一领域规则判定结果**

```python
def resolve_item_status(extraction_item: CanonicalExtractionItem | None, diffs: list[dict[str, str]]) -> VerificationStatus:
    if extraction_item is None:
        return VerificationStatus.FAIL
    if not diffs:
        return VerificationStatus.PASS
    if extraction_item.confidence < REVIEW_CONFIDENCE_THRESHOLD:
        return VerificationStatus.REVIEW
    return VerificationStatus.FAIL
```

- [ ] **Step 5: 让 artifact 接口返回索引而不是直接耦合原始内容**

```python
return {
    "items": [
        {
            "artifactId": artifact.artifact_id,
            "stageName": artifact.stage_name,
            "providerName": artifact.provider_name,
            "contentType": artifact.content_type,
            "storageUri": artifact.storage_uri,
            "summary": artifact.summary,
        }
        for artifact in artifacts
    ]
}
```

- [ ] **Step 6: 跑领域层和接口层测试**

Run: `uv run pytest tests/domain/test_verification_kernel.py tests/presentation/test_task_api.py -v`

Expected: PASS

- [ ] **Step 7: 提交**

```bash
git add src/backlabel_verify_service/domain src/backlabel_verify_service/presentation/api.py tests/domain/test_verification_kernel.py tests/presentation/test_task_api.py
git commit -m "feat: strengthen verification kernel and artifact index"
```

## Task 5: 补齐可观测性与 README 交付说明

**Files:**
- Create: `src/backlabel_verify_service/observability/tracing.py`
- Modify: `src/backlabel_verify_service/application/use_cases.py`
- Modify: `README.md`
- Test: `tests/application/test_use_cases.py`

- [ ] **Step 1: 先写 tracing 测试**

```python
async def test_verify_use_case_records_pipeline_metrics(
    task_repository,
    expected_field_provider,
    pipeline_registry,
    artifact_store,
    tracing_recorder,
) -> None:
    use_case = VerifyDocumentUseCase(
        task_repository=task_repository,
        expected_field_provider=expected_field_provider,
        pipeline_registry=pipeline_registry,
        artifact_store=artifact_store,
        tracing_recorder=tracing_recorder,
    )

    task = await use_case.submit(
        filename="label.png",
        file_bytes=b"fake-image",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        template_id=None,
        debug=True,
    )
    await use_case.run(task.task_id)

    assert tracing_recorder.metrics["pipeline_profile"] == "ocr_then_llm"
    assert "total_duration_ms" in tracing_recorder.metrics
```

- [ ] **Step 2: 运行测试确认 tracing 还没落地**

Run: `uv run pytest tests/application/test_use_cases.py::test_verify_use_case_records_pipeline_metrics -v`

Expected: FAIL

- [ ] **Step 3: 新建轻量 tracing recorder**

```python
class InMemoryTraceRecorder:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.metrics: dict[str, object] = {}

    def record_event(self, name: str, **payload: object) -> None:
        self.events.append(name)
        self.metrics.update(payload)
```

- [ ] **Step 4: 在 use case 中记录 traceId、pipeline profile、provider 耗时、最终状态**

```python
started_at = datetime.now(tz=UTC)
self._tracing.record_event("task_started", trace_id=task.trace_id, pipeline_profile=task.pipeline_profile.value)
# 执行 pipeline
self._tracing.record_event(
    "task_finished",
    trace_id=task.trace_id,
    pipeline_profile=task.pipeline_profile.value,
    total_duration_ms=duration_ms,
    final_status=task.report.status.value,
)
```

- [ ] **Step 5: 更新 README，明确当前完成度和下一阶段替换点**

```markdown
## 当前阶段

- 已完成：统一任务模型、统一报告格式、统一 mock pipeline 接口
- 未完成：真实 SVG 栅格化、真实 ROI、真实 OCR/VLM/LLM provider、数据库/对象存储

## 下一步替换顺序

1. Rasterizer / ROI
2. OCR runner
3. VLM runner
4. LLM correction runner
```

- [ ] **Step 6: 跑全量测试**

Run: `uv run pytest`

Expected: PASS

- [ ] **Step 7: 提交**

```bash
git add src/backlabel_verify_service/observability src/backlabel_verify_service/application/use_cases.py README.md tests/application/test_use_cases.py
git commit -m "docs: document platform foundation and observability hooks"
```

## 验收标准

- `application` 不再直接硬编码标准字段真相源和 pipeline mock 逻辑
- `presentation` 只做 HTTP 入参解析和 DTO 输出，不再拼领域细节
- 三条 pipeline 都通过统一 `PipelineRunner` 接口返回同一类 `CanonicalExtractionItem`
- `VerificationTask` 与 `VerificationReport` 带上时间戳、artifact 索引和统一错误对象
- `uv run pytest` 全通过
- README 明确当前阶段、替换点和真实 provider 接入方式

## 假设与默认值

- 这一轮只做“平台基础版重构”，不接真实外部 OCR/VLM/LLM 服务
- `artifact storage` 先用内存索引 + 伪 `storage_uri`，下一轮再替换对象存储
- benchmark 仍保留同步执行，等任务队列接入后再改成异步聚合
- `REVIEW` 规则本轮仍采用单阈值策略，后续可演进为字段级阈值
- `debug=true` 继续默认保留完整中间产物索引，但 API 返回索引，不直接内联大内容
