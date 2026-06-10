# backlabel-verify-service

包装背标文字核对服务，首版提供：

- `ocr_only`
- `vlm_only`
- `ocr_then_llm`

三条可插拔 pipeline 的统一任务编排、统一比对内核和统一报告结构。

## 开发

```bash
uv sync --extra dev
uv run pytest
uv run uvicorn backlabel_verify_service.app:app --reload
```

## 当前接口

- `POST /api/v1/verify`
- `GET /api/v1/tasks/{taskId}`
- `GET /api/v1/tasks/{taskId}/artifacts`
- `GET /api/v1/pipelines`
- `POST /api/v1/benchmarks/verify`
- `GET /api/v1/health`
- `GET /metrics`

## 可观测性

- 提交任务响应和任务查询相关响应会返回 `X-Trace-Id`，值与 JSON 里的 `traceId` 一致，便于串日志和指标。
- `/metrics` 提供 Prometheus 文本格式指标，当前覆盖：
  - `backlabel_verify_tasks_total`
  - `backlabel_verify_task_duration_ms`
  - `backlabel_verify_provider_duration_ms`
  - `backlabel_verify_artifact_writes_total`
- 当前 provider 耗时已经细分到 `mock-rasterizer`、`mock-roi`、`mock-ocr`、`mock-vlm`、`mock-llm` 阶段，后续替换真实 provider 时沿同一指标契约接入。

## 当前实现说明

- 当前 provider 为内置 `mock` 适配器，用来验证多引擎编排和统一报告链路
- 输入已按统一视觉入口建模，后续可替换成真实栅格化、ROI、OCR、VLM、LLM provider
- 任务存储目前为内存仓储，便于快速试错；后续可替换成数据库
- artifact 已拆成“索引仓储 + 内容存储”两层内存实现，应用层不再手写 `storage_uri`，后续可直接替换为对象存储或文件存储
