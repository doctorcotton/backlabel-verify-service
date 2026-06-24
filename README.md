# backlabel-verify-service

标准化背标核对平台。它的最终目标不是“单纯 OCR”，而是稳定地回答一件事：

`图稿里的真实文字内容，和系统记录的字段文本，到底是否一致。`

当前 v1 主线是：

- 先把图稿转成高质量整文转写结果
- 再基于转写结果做基础字段核对
- 给出可追溯的证据、artifact 和任务状态

## 项目边界

- `.ai` 不在主服务内处理
  - 上游先把 `.ai` 转成中间格式
  - 本服务只处理规范化后的输入
- 当前兼容输入：
  - `SVG`
  - `PDF`
  - `PNG/JPG`
- 最终只保留一种标准输入格式
  - 这件事不靠猜
  - 先用格式评估 harness 对 `SVG / PDF / PNG(JPG)` 打分
  - 再按固定规则冻结唯一标准格式

非目标：

- 不在服务内集成 Illustrator / `.ai` 转换链路
- 不把外部业务系统查询做成 v1 的硬前置
- 不把“实验脚本”冒充成正式架构

## v1 能力

- `POST /api/v1/transcriptions`
  - 提交转写任务
  - 输出整文 `fullText`、块级 `blocks[]`、执行阶段和 artifact
- `POST /api/v1/verifications`
  - 提交核对任务
  - 请求里直接传 `expectedFields`
  - 输出转写结果 + 字段级 `expected / actual / status`
- `GET /api/v1/tasks/{taskId}`
  - 查询任务状态、转写结果、核对结果、错误信息
- `GET /api/v1/tasks/{taskId}/artifacts`
  - 查询任务产物

兼容接口仍保留：

- `POST /api/v1/verify`
- `POST /api/v1/benchmarks/verify`
- `GET /api/v1/pipelines`

它们主要服务当前旧链路与专项实验，新的产品主线优先使用 `/transcriptions` 和 `/verifications`。

## 架构概览

```mermaid
flowchart LR
    A["上游 .ai 转中间格式"] --> B["平台标准输入(SVG/PDF/PNG/JPG)"]
    B --> C["normalize"]
    C --> D["parse_structured"]
    D --> E["transcribe_page_or_block"]
    E --> F["rewrite_or_recover"]
    F --> G["fuse_transcript"]
    G --> H["compare_fields"]
    H --> I["build_view"]
    G --> J["整文转写结果"]
    I --> K["字段核对结果"]
```

当前代码里已经拆成两类一等用例：

- `TranscribeDocumentUseCase`
  - 只负责输入标准化、结构化解析和整文转写
- `VerifyTranscriptionUseCase`
  - 只消费转写结果和调用方传入的 `expectedFields`

默认组合根已从 `application/service.py` 下沉到 `bootstrap/default_service_factory.py`，避免 application 层直接拼装 data adapter。

## 核心模型

- `NormalizedDocument`
- `TranscriptLine`
- `TranscriptBlock`
- `TranscriptionResult`
- `ExpectedFieldInput`
- `FieldVerificationResult`
- `VerificationResult`

旧的 `PipelineProfile` 仍为兼容链路保留，但它不再代表平台主编排模型。

## API 契约

### 1. 提交转写任务

`POST /api/v1/transcriptions`

`multipart/form-data`

- `file`: 必填，图稿文件
- `documentId`: 可选，业务透传
- `templateId`: 可选，业务透传
- `debug`: 可选，是否保留更多 artifact

返回：

```json
{
  "taskId": "task_xxx",
  "traceId": "trace_xxx"
}
```

### 2. 提交核对任务

`POST /api/v1/verifications`

`multipart/form-data`

- `file`: 必填，图稿文件
- `expectedFields`: 必填，JSON 字符串
- `documentId`: 可选，业务透传
- `templateId`: 可选，业务透传
- `debug`: 可选

`expectedFields` 结构：

```json
[
  {
    "fieldKey": "ingredients",
    "expectedText": "饮用水，白砂糖",
    "comparisonRule": "exact_match",
    "required": true,
    "reviewConfidenceThreshold": 0.6
  }
]
```

### 3. 查询任务

`GET /api/v1/tasks/{taskId}`

新任务会返回：

- `taskKind`
- `transcription.fullText`
- `transcription.blocks[]`
- `verification.summary`
- `verification.items[]`
- `artifacts`
- `traceId`

## 调用示例

### 转写

```bash
curl -X POST http://127.0.0.1:8000/api/v1/transcriptions \
  -F "file=@/absolute/path/label.png" \
  -F "documentId=demo-doc" \
  -F "debug=true"
```

### 核对

```bash
curl -X POST http://127.0.0.1:8000/api/v1/verifications \
  -F "file=@/absolute/path/label.png" \
  -F 'expectedFields=[{"fieldKey":"ingredients","expectedText":"饮用水，白砂糖","comparisonRule":"exact_match","required":true,"reviewConfidenceThreshold":0.6}]' \
  -F "documentId=demo-doc" \
  -F "debug=true"
```

## 输入标准格式评估

仓库内置了格式冻结用的评分逻辑：

- 代码：`src/backlabel_verify_service/application/format_evaluator.py`
- 测试：`tests/application/test_format_evaluator.py`

固定评分维度：

- `transcription_accuracy`
- `layout_preservation`
- `evidence_stability`
- `provider_compatibility`
- `conversion_stability`
- `runtime_cost`

冻结规则：

1. 总分最高者胜
2. 若总分并列，优先 `evidence_stability`
3. 若仍并列，优先 `operational_complexity` 更低的方案

这一步的作用不是替代真实评测，而是把“最终只保留一种输入格式”的决策规则写死，避免后面反复拍脑袋。

## 开发

```bash
uv sync --extra dev
uv run python -m pytest
uv run uvicorn backlabel_verify_service.app:app --reload
```

如果要跑新的 `agent_vlm_only` 字段区域并行识别链路，建议先复制 agent 专用环境文件：

```bash
cp .env.agents.example .env.agents.local
```

加载优先级：

1. 进程里已经显式导出的环境变量
2. 仓库根目录 `.env.agents.local`
3. 代码里的默认回退值

这样可以把 `manager/referee` agent 的配置和 `vllm/kimi/qwen` OCR provider 的配置拆开管理，不和通用 `OPENAI_*` 混在一起。

### agent_vlm_only：测试集 vs 测评集

仓库将 **代码测试集** 与 **prompt 测评集** 分开维护：

| | 测试集 | 测评集 |
|---|---|---|
| 路径 | `tests/fixtures/agent_vlm_verbatim/` | `eval/agent_vlm_verbatim/` |
| 目的 | 测核对内核、指标聚合、manifest schema | 测 prompt / 真实 VLM 识别质量 |
| 样本 | 可合成、可占位图（stub 回放） | **真实背标，人工维护** |
| 运行 | CI pytest | 本地手动脚本 |

```bash
# 测试集（CI 默认，不依赖真实 VLM）
uv run pytest tests/test_agent_vlm_verbatim_eval.py -q

# 测评集（prompt 评测，需配置 .env.agents.local）
cp .env.agents.example .env.agents.local
./scripts/run_agent_vlm_prompt_eval.sh
```

测评集维护说明见 `eval/agent_vlm_verbatim/README.md`。日常维护 **PNG + sample JSON** 配对样本：

```bash
# samples/{slug}.png + samples/{slug}.sample.json
./scripts/compile_eval_manifest.sh
```

可选：若手头有 SVG + 契约 bbox，仍可用 `ingest_svg_eval_sample.sh` 生成 PNG 后导出 sample JSON。

## OCR / MinerU / 真实样本调试

### PaddleOCR

```bash
uv python install 3.13
uv venv --python 3.13
uv sync --extra dev --extra paddle
```

注意：

- `paddlepaddle 3.3.0` 当前只支持 Python `3.12` 和 `3.13`
- 如果本机默认是 Python `3.14`，请先切到 `3.13`

### MinerU 官方 API

```bash
export MINERU_API_KEY="你的Token"
export MINERU_API_BASE="https://mineru.net"
```

当前 PDF 路径采用：

- `MinerU 官方 API`
- `pypdfium2`
- 块级 fallback OCR

### 真实文件专项测试

```bash
uv sync --extra dev --extra paddle
RUN_REAL_FILE=1 UV_CACHE_DIR=/tmp/uv-cache uv run pytest tests/integration/test_real_svg_verify.py -v -s
RUN_REAL_FILE=1 UV_CACHE_DIR=/tmp/uv-cache uv run pytest tests/integration/test_real_svg_visual_baseline.py -v -s
RUN_REAL_FILE=1 OPENAI_API_KEY=你的key OPENAI_BASE_URL=http://127.0.0.1:8787/v1 OPENAI_MODEL=gpt-5.5 OPENAI_API_MODE=chat_completions UV_CACHE_DIR=/tmp/uv-cache PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True uv run pytest tests/integration/test_real_svg_openai_postprocess.py -v -s
```

如果走 OpenAI 兼容视觉后处理链路，当前仓库已经验证两条官方兼容入口：

- `Kimi` 官方兼容接口
  - `base URL`: `https://api.moonshot.cn/v1`
  - 包装脚本：`./scripts/run_kimi_real_svg_test.sh`
- `Qwen` 官方兼容接口
  - `base URL`: `https://dashscope.aliyuncs.com/compatible-mode/v1`
  - 包装脚本：`./scripts/run_qwen_real_svg_test.sh`

如果走 Kimi 兼容接口：

```bash
./scripts/run_kimi_real_svg_test.sh
```

如果走 Qwen 兼容接口：

```bash
./scripts/run_qwen_real_svg_test.sh
```

如果不走包装脚本，直接用 Qwen 官方兼容 base URL 跑真实文件测试：

```bash
RUN_REAL_FILE=1 OPENAI_API_KEY=你的key OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1 OPENAI_MODEL=qwen3.7-plus OPENAI_API_MODE=chat_completions UV_CACHE_DIR=/tmp/uv-cache PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True uv run pytest tests/integration/test_real_svg_openai_postprocess.py -v -s
```

如果要看真实 PDF 结构化解析：

```bash
RUN_REAL_MINERU_API=1 MINERU_API_KEY=你的token MINERU_REAL_PDF_PATH=/绝对路径/样本.pdf uv run pytest tests/integration/test_real_mineru_api_parse.py -v -s
```

## 当前已知实现策略

- SVG 会先统一进入视觉入口，但命中 `pv-text-slot-region-contract` 时优先读结构化文本
- PDF 会优先走 `MinerU` 结构化块，再按块级回退 OCR
- 默认任务存储仍是内存仓储，便于快速迭代
- artifact 已拆成“索引仓储 + 内容存储”两层
- 新任务主线优先输出 `transcription` 与 `verification`；旧 `report` 仍保留给兼容链路
