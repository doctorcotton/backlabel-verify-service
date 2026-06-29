# backlabel-verify-service

标准化背标核对服务，正式主线只做一件事：

`把图稿中的真实可见文字，与系统字段文本做可追溯核对。`

当前默认内核已经统一到 `agent_block_vlm`。旧 `ocr_only / ocr_then_llm` 主链已退出正式入口，不再作为产品主路径维护。

## 正式能力

- `POST /api/v1/verifications`
  - 正式核对入口
  - 输入 `expectedFields`
  - 返回 `transcription`、`verification`、artifact、traceId
- `POST /api/v1/agent-verifications`
  - 兼容别名
  - 与 `/api/v1/verifications` 走同一条 `agent_block_vlm` 内核
  - 默认比较规则仍保持 agent 路由现有语义
- `GET /api/v1/tasks/{taskId}`
  - 查询任务状态、核对结果、错误信息、artifact
- `GET /api/v1/tasks/{taskId}/artifacts`
  - 查询产物索引
- `GET /api/v1/pipelines`
  - 返回当前仍受支持的正式能力面

## 输入契约

正式核对入口当前只支持：

- `PNG`
- `JPG/JPEG`
- `SVG`

说明：

- `SVG` 会先经 `ResvgSourceDocumentPreprocessor` 转成 `PNG`，再进入 `agent_block_vlm`
- `PDF` 不再属于正式核对入口契约；若未来要支持，需要单独定义页图/切块合同
- `.ai` 仍不在服务内处理

## 已下线路由

以下旧入口现在会直接返回 `410`，并提示改用 `/api/v1/verifications`：

- `POST /api/v1/verify`
- `POST /api/v1/benchmarks/verify`
- `POST /api/v1/transcriptions`

## 架构摘要

正式主线流程：

```mermaid
flowchart LR
    A["Upload PNG/JPG/SVG"] --> B["normalize"]
    B --> C["block plan"]
    C --> D["block split"]
    D --> E["multi-provider OCR"]
    E --> F["referee"]
    F --> G["fuse transcript"]
    G --> H["compare fields"]
```

边界约束：

- presentation 层只做入参解析、合同校验、结果序列化
- application 层只编排任务与用例
- data 层负责 block-vlm runtime、provider fanout、SVG 预处理等细节

## API 示例

### 正式核对

```bash
curl -X POST http://127.0.0.1:8000/api/v1/verifications \
  -F "file=@/absolute/path/label.svg" \
  -F 'expectedFields=[{"fieldKey":"ingredients","expectedText":"饮用水，白砂糖","comparisonRule":"exact_match","required":true,"reviewConfidenceThreshold":0.6}]' \
  -F "documentId=demo-doc" \
  -F "debug=true"
```

成功后可在 artifact 中看到：

- `source_file`
- `normalize`
- `svg_to_png`（若源文件是 SVG）
- `page_layout_plan`
- `block_split_execute`
- `block_provider_matrix`
- `block_referee_decision`
- `agent_verification_result`
- `verification_result`

## 开发

```bash
uv sync --extra dev
uv run python -m pytest
uv run uvicorn backlabel_verify_service.app:app --reload
```

## 环境配置

Agent 相关能力（manager / referee / OCR provider）通过 `.env.agents.local` 或进程环境变量注入：

```bash
cp .env.agents.example .env.agents.local
# 编辑 API Key、base URL、AGENT_OCR_PROVIDER_SPECS 等
```

常用变量：

| 变量 | 用途 |
|---|---|
| `AGENT_LOCATOR_*` | 字段区域定位（可与 OCR 使用不同模型） |
| `AGENT_MANAGER_*` | manager agent / block 规划 |
| `AGENT_REFEREE_*` | 多 provider 结果裁判 |
| `AGENT_OCR_PROVIDER_SPECS` | JSON 数组，定义 fanout OCR provider 列表 |
| `AGENT_DETECT_MAX_SIDE` / `AGENT_OCR_CROP_MAX_SIDE` | 定位/OCR 输入图最长边，控制 token |
| `AGENT_MAX_OCR_CANDIDATES` | locate 后 OCR 的候选数上限 |
| `AGENT_REGION_DETECT_CACHE_DIR` | 定位结果磁盘缓存（测评/生产共用） |
| `EVAL_BENCHMARK_CONCURRENCY` | 测评并行样本数（仅 harness） |
| `LANGSMITH_*` | 可选 tracing（见下文） |

阿里云 DashScope（Qwen）需将 `*_API_MODE` 设为 `chat_completions`，base URL 一般为 `https://dashscope.aliyuncs.com/compatible-mode/v1`。

## agent_vlm_only 评测能力

字段级 `agent_vlm_only` 不再挂在默认服务装配上，只保留为离线评测/专项测试能力。

如需运行该能力：

```bash
cp .env.agents.example .env.agents.local
uv run pytest tests/test_agent_vlm_verbatim_eval.py -q
./scripts/run_agent_vlm_prompt_eval.sh
```

Qwen / DashScope 专跑（单 `qwen` provider，避免多 provider 干扰测评）：

```bash
export QWEN_API_KEY=sk-...
./scripts/run_qwen_agent_vlm_prompt_eval.sh
```

现在应显式通过 `VerificationApplicationService.build_agent_field_eval()` 构建评测服务，而不是复用默认生产装配。测评集维护说明见 [`eval/agent_vlm_verbatim/README.md`](eval/agent_vlm_verbatim/README.md)。

## LangSmith Profiling（可选）

默认关闭，不影响 CI 与日常开发。开启后可在 [LangSmith Web UI](https://smith.langchain.com) 查看 field / block 链路的嵌套 span 与各 stage 耗时（定位 → OCR fanout → 裁判），按 `sampleId`、`fieldKey`、`trace_id` 过滤。

```bash
uv sync --extra observability
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=lsv2_...
export LANGSMITH_PROJECT=backlabel-verify-eval
./scripts/run_qwen_agent_vlm_prompt_eval.sh
```

打开 LangSmith → 对应 Project → Traces，即可看到 `eval_sample` → `field_region_detect` / `provider_ocr` / `field_referee_decide` 等层级。测评 JSON 报告现含 `results[].stageBreakdownMs` 与 `tokenUsage`，可与 LangSmith waterfall 对照。

## 备注

- 默认任务仓储仍是内存实现，便于快速迭代
- artifact 已拆成“索引仓储 + 内容存储”两层
- `consensus-transcriptions` 当前保持原状，本次没有继续收口
