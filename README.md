# backlabel-verify-service

包装背标文字核对服务，首版提供：

- `ocr_only`
- `vlm_only`
- `ocr_then_llm`

三条可插拔 pipeline 的统一任务编排、统一比对内核和统一报告结构。

## 开发

```bash
uv sync --extra dev
uv run python -m pytest
uv run uvicorn backlabel_verify_service.app:app --reload
```

### 本机接入 PaddleOCR

当前默认 OCR provider 已切到 `PaddleOCR`，但依赖按可选 extra 管理，默认测试不会强依赖本机已安装 Paddle。

```bash
uv python install 3.13
uv venv --python 3.13
uv sync --extra dev --extra paddle
uv run python -m pytest
```

macOS Apple Silicon 首期按 CPU-only 路径接入，推荐安装组合：

- `paddlepaddle==3.3.0`
- `paddleocr`

注意：

- `paddlepaddle 3.3.0` 当前只支持 Python `3.12` 和 `3.13`
- 如果你本机默认是 Python `3.14`，`uv sync --extra paddle` 会失败，需要先切到 `3.13`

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
- 当前 provider 耗时已经细分到 `mock-rasterizer`、`mock-roi`、`paddleocr-ppocrv5-server`、`mock-vlm`、`mock-llm` 阶段，后续替换真实 provider 时沿同一指标契约接入。

## 当前实现说明

- `ocr_only` 与 `ocr_then_llm` 已共享同一套 PaddleOCR 抽取阶段，字段级结果通过统一领域投影规则生成
- PaddleOCR provider 采用惰性加载，不在 FastAPI 启动时初始化模型
- 输入已按统一视觉入口建模，当前 ROI 仍为占位阶段，后续可继续替换成真实栅格化、ROI、VLM、LLM provider
- 任务存储目前为内存仓储，便于快速试错；后续可替换成数据库
- artifact 已拆成“索引仓储 + 内容存储”两层内存实现，应用层不再手写 `storage_uri`，后续可直接替换为对象存储或文件存储
