# backlabel-verify-service

标准化背标核对服务，正式主线只做一件事：

`把 Adobe 导出的最终大图中的真实可见文字，与期望文本做可追溯核对。`

当前默认内核已经统一到 `agent_block_vlm`。旧 `ocr_only / ocr_then_llm` 主链已退出正式入口，不再作为产品主路径维护。

## 正式能力

- `POST /api/v1/verifications`
  - 正式核对入口
  - 输入 `expectedFields` 或 `expectedFullText`
  - 可选输入 `layoutEvidence`：BatchTag 输出的转曲轮廓 sidecar；v1 仅定位，v2 才能结合只读字形字典形成确定性证据
  - 返回 `transcription`、`verification`、artifact、traceId
- `POST /api/v1/agent-verifications`
  - 兼容别名
  - 与 `/api/v1/verifications` 走同一条 `agent_block_vlm` 内核
  - 默认比较规则仍保持 agent 路由现有语义
- `GET /api/v1/tasks/{taskId}`
  - 查询任务状态、核对结果、错误信息、artifact
- `GET /api/v1/tasks/{taskId}/report`
  - 返回可复用的结构化报告合同：任务概览、执行步骤、关键结论、字段明细和 artifact
- `GET /api/v1/tasks/{taskId}/report.html`
  - 返回单文件 HTML 报告，包含状态分布、步骤时间线、字段表格和可打印导出；页面只消费任务结果，不会再次调用模型 API
- `GET /api/v1/tasks/{taskId}/artifacts`
  - 查询产物索引
- `GET /api/v1/tasks/{taskId}/artifacts/{artifactId}/content`
  - 读取当前任务所属 artifact 内容；报告画布用它加载原图和 `page_layout_plan`
- `GET /api/v1/pipelines`
  - 返回当前仍受支持的正式能力面

## 输入契约

正式核对入口当前只支持：

- `PNG`
- `JPG/JPEG`

说明：

- 正式真相源应为 Adobe 导出的最终大图
- `SVG` / `PDF` / `.ai` 不属于正式核对入口契约；若未来要支持，需要单独定义渲染和验收边界

## 已下线路由

以下旧入口现在会直接返回 `410`，并提示改用 `/api/v1/verifications`：

- `POST /api/v1/verify`
- `POST /api/v1/benchmarks/verify`
- `POST /api/v1/transcriptions`

## 架构摘要

正式主线流程：

```mermaid
flowchart LR
    A["Upload Adobe PNG/JPG"] --> B["normalize"]
    B --> C["block plan"]
    C --> D["block split"]
    D --> E["primary OCR"]
    E -->|"失败/非法/低置信/歧义"| F["one secondary OCR"]
    F --> G["fuse transcript"]
    G --> H["compare fields / full text"]
    H --> I["outline v2 + glyph dictionary"]
    I --> J["PASS / FAIL / REVIEW gate"]
```

边界约束：

- presentation 层只做入参解析、合同校验、结果序列化
- application 层只编排任务与用例
- data 层负责 block-vlm runtime、provider fanout、超大 PNG 切块等细节

## API 示例

### 正式核对

```bash
curl -X POST http://127.0.0.1:8000/api/v1/verifications \
  -F "file=@/absolute/path/adobe-export.png" \
  -F 'expectedFullText=饮用水，白砂糖' \
  -F "documentId=demo-doc" \
  -F "debug=true"
```

成功后可在 artifact 中看到：

- `source_file`
- `normalize`
- `page_layout_plan`
- `block_split_execute`
- `block_provider_matrix`
- `block_referee_decision`
- `agent_verification_result`
- `verification_overlay`
- `visual_evidence` / `verification_overlay_image`：字段与真实轮廓单元覆盖图；v1、哈希不符、未知字形或不可判定顺序只会标为 `UNRESOLVED`
- `unknown_glyphs` / `unknown_glyphs_contact_sheet`：离线维护字形字典所需的未知字形清单和裁图，不属于测评集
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

如果使用 OpenAI 兼容的任务执行网关（例如 `https://codex.ai02.cn/v1`），只需把它配置到执行端环境变量；报告页面不需要、也不会读取这个 Token：

```bash
export AGENT_MANAGER_BASE_URL=https://codex.ai02.cn/v1
export AGENT_MANAGER_API_KEY='在本机环境注入，不要提交到仓库'
export AGENT_MANAGER_MODEL=gpt-5.6-terra
export AGENT_MANAGER_API_MODE=responses

# OCR provider 若也走同一网关，使用一个 primary provider；maxConcurrency 是单进程并发保护。
export AGENT_OCR_PROVIDER_SPECS='[{"name":"codex","baseUrl":"https://codex.ai02.cn/v1","apiKey":"在本机环境注入","model":"gpt-5.6-terra","apiMode":"responses","tier":"primary","priority":0,"maxConcurrency":1}]'
```

执行完成后使用返回的 `taskId` 获取两种报告：JSON 适合前端复用，HTML 适合人工查看和归档。模型 API 的调用仍只发生在任务执行阶段，HTML 生成是本地确定性渲染。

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
| `BACKLABEL_GLYPH_DICTIONARY_PATH` | `glyph-dictionary/v1` 只读版本文件；未配置时使用空字典并全部 REVIEW |
| `BACKLABEL_MAX_CONCURRENT_TASKS` / `BACKLABEL_MAX_PENDING_TASKS` | 任务并发槽位和等待队列上限，默认 2 / 16 |
| `BACKLABEL_MAX_UPLOAD_BYTES` / `BACKLABEL_LAYOUT_EVIDENCE_MAX_BYTES` | 正式图片和 sidecar 上传上限，默认 100 MiB / 16 MiB |

自动放行只开放给带显式 `fieldKey` 的普通横排字段：语义必须逐字精确一致、PNG SHA 必须匹配、全部轮廓单元必须 eligible，并且字典映射均为已审批单码点。`expectedFullText` 因全页阅读顺序无法可靠证明，固定进入 `REVIEW`。离线字典命令：

```bash
uv run backlabel-glyph-dictionary validate /config/glyph-dictionary.json
uv run backlabel-glyph-dictionary merge \
  --base /config/glyph-dictionary.json \
  --mappings ./approved-glyph-mappings.json \
  --output ./glyph-dictionary.next.json \
  --version 2026-07-17
```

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
