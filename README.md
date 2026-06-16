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

### 本机接入 PDF 分块识别

PDF 路径当前采用 `MinerU 官方 API + pypdfium2`：

- `pypdfium2` 负责把 PDF 渲染成页图，供块级裁图 fallback 使用
- 服务端会把当前上传的 PDF bytes 代传到 `MinerU` 官方精准解析 API
- `MinerU` 返回结构化块后，服务优先直接使用块文本
- 当块文本缺失、低置信，或 block type 命中 `table` 时，服务会把对应块裁成 PNG，再回退到块级 OCR

当前仓库默认直连 `MinerU` 官方 API，不再依赖本地 `mineru` CLI。未配置 API 凭证时，PDF 任务会直接报结构化解析失败，而不是偷偷退回“整页 OCR”。

服务当前约定使用下面两个环境变量：

```bash
export MINERU_API_KEY="你的Token"
export MINERU_API_BASE="https://mineru.net"
```

行为说明：

- `MINERU_API_KEY`：必填，服务会以 `Authorization: Bearer <token>` 调用官方 API
- `MINERU_API_BASE`：可选，默认 `https://mineru.net`
- 解析器固定使用官方精准解析 API 的 `file-urls/batch -> PUT 上传 -> batch/task 轮询 -> 下载 full_zip_url` 链路
- 默认解析参数：
  - `model_version=vlm`
  - `language=ch`
  - `enable_table=true`
  - `enable_formula=true`
  - `is_ocr=true`
- 默认轮询参数：
  - `poll_interval=2s`
  - `timeout=180s`

### 真实文件专项测试

真实样本专项测试默认不进入常规回归，需要手动显式触发。

前置依赖：

```bash
uv sync --extra dev --extra paddle
```

运行命令：

```bash
RUN_REAL_FILE=1 UV_CACHE_DIR=/tmp/uv-cache uv run pytest tests/integration/test_real_svg_verify.py -v -s
```

查看不用 SVG 文本契约、只走纯视觉链路的当前基线结果：

```bash
RUN_REAL_FILE=1 UV_CACHE_DIR=/tmp/uv-cache uv run pytest tests/integration/test_real_svg_visual_baseline.py -v -s
```

查看纯视觉 OCR + OpenAI 视觉后处理的真实字段结果：

```bash
RUN_REAL_FILE=1 OPENAI_API_KEY=你的key OPENAI_BASE_URL=http://127.0.0.1:8787/v1 OPENAI_MODEL=gpt-5.5 OPENAI_API_MODE=chat_completions UV_CACHE_DIR=/tmp/uv-cache PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True uv run pytest tests/integration/test_real_svg_openai_postprocess.py -v -s
```

如果切到 Kimi 兼容接口，可直接替换模型配置：

```bash
RUN_REAL_FILE=1 OPENAI_API_KEY=你的key OPENAI_BASE_URL=https://api.moonshot.cn/v1 OPENAI_MODEL=kimi-k2.6 OPENAI_API_MODE=chat_completions UV_CACHE_DIR=/tmp/uv-cache PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True uv run pytest tests/integration/test_real_svg_openai_postprocess.py -v -s
```

如果本机已经配置了 `KIMI_API_KEY`，也可以直接用仓库里的本地脚本：

```bash
./scripts/run_kimi_real_svg_test.sh
```

脚本行为：

- 自动把 `KIMI_API_KEY`、`KIMI_BASE_URL`、`KIMI_MODEL` 映射到现有 `OPENAI_*` 测试链路
- 默认补齐 `RUN_REAL_FILE=1`、`OPENAI_API_MODE=chat_completions`、`UV_CACHE_DIR=/tmp/uv-cache`
- 不传参数时默认执行 `tests/integration/test_real_svg_openai_postprocess.py`
- 也可以复用同一套 Kimi 环境跑别的命令，例如：

```bash
./scripts/run_kimi_real_svg_test.sh uv run pytest tests/integration/test_real_svg_openai_postprocess.py -k nutrition -v -s
```

查看真实 PDF 通过 MinerU 官方 API 的结构化解析结果：

```bash
RUN_REAL_MINERU_API=1 MINERU_API_KEY=你的token MINERU_REAL_PDF_PATH=/绝对路径/样本.pdf uv run pytest tests/integration/test_real_mineru_api_parse.py -v -s
```

说明：

- 测试样本来自 `tests/红包电解质水-有糖版-标签-青柠6.0-ZHA-202501223-制表符、取消串联 (2).svg`
- 固定正确答案文档位于 `tests/fixtures/real_svg_backlabel_expected.json`
- 服务会保留 SVG 转 PNG 的统一视觉入口，但对带 `pv-text-slot-region-contract` 的 SVG 会优先直接读取结构化文字，避免营养表这类超小多列排版被 OCR 串列
- OpenAI 视觉后处理现在通过 `VisionModelClient` 抽象接入，默认实现是 `OpenAiCompatibleVisionModelClient`；切 Kimi、Moonshot 或本地 OpenAI 兼容代理时，优先只改 `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_API_MODE`
- Kimi 文档示例采用 OpenAI 兼容的 `chat.completions + image_url(base64)` 方式，因此当前专项测试默认建议 `OPENAI_API_MODE=chat_completions`
- 该测试定位为本地手动冒烟，不作为默认 CI 回归项

## 当前接口

- `POST /api/v1/verify` 支持 PNG/JPEG 等位图，也支持上传 SVG/PDF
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
- `verify` 与 `benchmarks/verify` 现在会自动接受 SVG 上传，并在数据层统一栅格化成 PNG 后再交给后续 pipeline
- PDF 输入现在会先走 `MinerU` 结构化解析，产出 `document_parse`、`block_plan`、`block_crop` 等 artifact
- 对 PDF 块文本，当前优先使用 `MinerU` 结果；低置信、缺字、表格块会回退到局部裁图 OCR
- 块级 fallback OCR 与整页 layout-aware OCR 已分开：整页仍走 `SVG contract -> LayoutAware -> PaddleOCR`，块裁图直接走纯块 OCR
- 对带文本契约的 SVG，抽取阶段会优先读取 `pv-text-slot-region-contract`，无法命中时再回退到 PaddleOCR
- 输入已按统一视觉入口建模，当前 ROI 仍为占位阶段，后续可继续替换成真实栅格化、ROI、VLM、LLM provider
- 任务存储目前为内存仓储，便于快速试错；后续可替换成数据库
- artifact 已拆成“索引仓储 + 内容存储”两层内存实现，应用层不再手写 `storage_uri`，后续可直接替换为对象存储或文件存储
