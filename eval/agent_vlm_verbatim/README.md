# agent_vlm_verbatim 测评集

本目录存放 **prompt 测评集**，与 `tests/fixtures/agent_vlm_verbatim/` 的 **代码测试集** 分离。

| | 测试集 (`tests/fixtures/`) | 测评集 (`eval/`) |
|---|---|---|
| 目的 | 测代码逻辑（核对内核、指标聚合、schema） | 测 prompt / VLM 识别质量 |
| 样本来源 | 可合成、可占位图 | **必须真实背标，人工维护** |
| 运行方式 | `pytest`（CI 默认） | `./scripts/run_agent_vlm_prompt_eval.sh` |
| 是否进 CI | 是 | 否（本地 / nightly 手动） |

## 目录结构（PNG + JSON）

维护单元是 **一张 PNG + 一个同名 sample JSON**，二者放在同一目录，通过 `sampleSlug` 绑定：

```
eval/agent_vlm_verbatim/
├── manifest.json                              # 编译产物：跑测评时读取
└── samples/
    ├── qingning_sugar_backlabel.png
    ├── qingning_sugar_backlabel.sample.json
    ├── baola_bear_npj_classic_v2.png
    └── baola_bear_npj_classic_v2.sample.json
```

关系约定：

| 文件 | 作用 |
|---|---|
| `{slug}.png` | 真实背标图（人工放入或导出） |
| `{slug}.sample.json` | 该图的字段 golden、bbox、标签（**人工维护**） |
| `manifest.json` | 由编译脚本从所有 `*.sample.json` 展开生成，**不要手改** |

编译 manifest：

```bash
./scripts/compile_eval_manifest.sh
```

跑 prompt 测评：

```bash
./scripts/run_agent_vlm_prompt_eval.sh
```

### LangSmith Profiling（可选）

在 LangSmith UI 查看每条样本的定位 / OCR / 裁判耗时瀑布图（无需 LangChain 重写）：

```bash
uv sync --extra observability
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=lsv2_...
export LANGSMITH_PROJECT=backlabel-verify-eval
./scripts/run_qwen_agent_vlm_prompt_eval.sh
```

打开 [LangSmith](https://smith.langchain.com) → 对应 Project → 按 metadata 中的 `sampleId` 过滤 trace。对比 waterfall 中 `region_detection`（定位）与 `provider_ocr`（OCR）单次耗时，定位慢时查 `AGENT_LOCATOR_MODEL` / `AGENT_DETECT_MAX_SIDE`；OCR 慢时查裁切尺寸与 provider 数量。

### 基线对照（优化前后）

仓库内已存档串行基线报告 [`reports/timing-probe-20260626.json`](reports/timing-probe-20260626.json)（12 样本、单 qwen、~284s 墙钟）。跑新基线：

```bash
./scripts/run_eval_baseline_serial.sh
# 或指定输出路径：
./scripts/run_eval_baseline_serial.sh eval/agent_vlm_verbatim/reports/baseline-serial.json
```

优化 preset 后对比同 manifest 的报告字段：

| 指标 | 说明 |
|---|---|
| `summary.totalWallMs` | 总墙钟 |
| `summary.aggregateStageMs` | 各阶段累计耗时 |
| `summary.aggregateTokenUsage` | 总 prompt/completion token |
| `summary.tokensByStage` | 按 stage 拆分 token |
| `summary.tokensPerSampleAvg` | 平均每样本 token |
| `summary.cacheHitRate` | 定位/OCR 磁盘缓存命中率（二次跑应接近 100%） |
| `verbatim_recognition_accuracy` 等 | 准确率不可回退 |

### 性能与 Token Eval Preset

测评与生产 field agent **共用同一套运行时**，通过 env 调优。Qwen 专跑脚本 [`run_qwen_agent_vlm_prompt_eval.sh`](../../scripts/run_qwen_agent_vlm_prompt_eval.sh) 已 export 下列 preset；通用脚本 [`run_agent_vlm_prompt_eval.sh`](../../scripts/run_agent_vlm_prompt_eval.sh) 默认开启并发 3 与磁盘缓存目录。

| 变量 | 测评建议 | 墙钟 | Token |
|---|---|---|---|
| `EVAL_BENCHMARK_CONCURRENCY` | **3**（API 宽裕可 **4**） | 样本并行 ÷3～4 | — |
| `AGENT_OCR_PROVIDER_SPECS` | **单条** provider | 消除 fanout | OCR token ÷N |
| `AGENT_LOCATOR_MODEL` | **`qwen-vl-plus`** 等小/fast 模型 | 定位 latency ↓ | 定位输入 ↓ |
| OCR `model`（provider spec） | **`qwen3.7-plus`** 等精度模型 | — | OCR 质量主力 |
| `AGENT_DETECT_MAX_SIDE` | **1600** | 定位略快 | 定位视觉 token ↓ |
| `AGENT_LOCATOR_IMAGE_DETAIL` | **low** | 定位略快 | 定位视觉 token ↓↓ |
| `AGENT_MAX_LOCATE_CANDIDATES` | **1** | 定位略快 | bbox 输出 ↓ |
| `AGENT_MAX_OCR_CANDIDATES` | **1** | OCR 单次 | OCR 调用 ↓ |
| `AGENT_OCR_CROP_MAX_SIDE` | **2048** | — | OCR 输入可控 |
| `AGENT_OCR_IMAGE_DETAIL` | **auto**（长文本 original，其余 low） | — | OCR 视觉 token ↓ |
| `AGENT_OCR_MAX_OUTPUT_TOKENS` | **1024** | — | completion 上限 |
| `AGENT_ENABLE_PIXEL_AUDIT` | **1** | 歧义字段略增 | 启用 `logprobs + 局部像素裁决` |
| `AGENT_LOGPROB_MARGIN_THRESHOLD` | **0.2** | — | top1/top2 过近时触发 |
| `AGENT_AUDIT_CONFUSION_SETS` | `0O,o0,1Il,5S,2Z,8B` | — | 首版仅覆盖易混淆字符集 |
| `AGENT_PIXEL_REFINE_PADDING_PX` | **16** | 局部裁图略增 | 放大字符轮廓差异 |
| `AGENT_PIXEL_REFINE_MAX_CALLS_PER_FIELD` | **6** | 限制最坏延迟 | 防止长文本炸调用数 |
| `AGENT_REGION_DETECT_CACHE_DIR` | `eval/.cache/region-detect` | 二次跑定位 ~0 | 定位 API 省略 |
| `AGENT_OCR_CACHE_DIR` | `eval/.cache/ocr` | 迭代 prompt 时 OCR ~0 | OCR API 省略 |
| `AGENT_DISABLE_THINKING` | **1** | latency ↓ | thinking token ↓ |

报告 JSON 含 `summary.totalWallMs`、`aggregateStageMs`、`aggregateTokenUsage`、`tokensByStage`、`tokensPerSampleAvg`、`cacheHitRate`，及每条 `results[]` 的 `stageBreakdownMs` / `tokenUsage`。

质量失败不再只看笼统的 `recognition_mismatch`。报告同时提供：

- `failures[].failureCategory`：区分数据契约错误、Provider 调用错误、结构化输出错误、Provider 空文本、真实识别文本不一致、状态/diff/bbox 不一致
- `failures[].failedChecks`：列出实际失败的质量检查项
- `failures[].providerDiagnostics`：按候选框记录 Provider 的原始文本、审计后文本、置信度、理由、错误与并发保护状态
- `failures[].refereeDiagnostic`：记录最终裁决文本、理由、候选框和 Provider
- `summary.failureCategoryCounts`：按根因类别聚合
- `summary.datasetDiagnostics`：标出 golden/expected 契约错误和 bbox 占位警告

其中 `provider_empty_text` 表示模型调用和结构化解析都没有报错，但 Provider 返回的文字为空；`provider_output_invalid` 表示模型响应无法解析为约定结构；`dataset_contract_error` 才表示正确字段准备存在硬错误。`PLACEHOLDER_GOLDEN_BOUNDING_BOX` 仅是定位标注警告，不会被误算成文本识别失败。

像素裁决开启后，报告还会补充：

- `ambiguityTriggerRate`
- `ambiguityResolvedRate`
- `perConfusionPairAccuracy`
- `pixelRefineWallMs`
- `pixelRefineTokenUsage`

```bash
./scripts/run_qwen_agent_vlm_prompt_eval.sh --concurrency 3 \
  --output eval/agent_vlm_verbatim/reports/qwen-$(date +%Y%m%d-%H%M%S).json
```

**预期（12 样本）**：优化 preset + 并发 3 → 墙钟 **~70–100s**；二次跑（缓存命中）→ 墙钟再降 **~50%**（定位阶段省略）。

## sample JSON 格式

```json
{
  "sampleSlug": "baola_bear_npj_classic_v2",
  "imageFile": "baola_bear_npj_classic_v2.png",
  "tags": ["baola_bear", "milk_foam_wine"],
  "fields": [
    {
      "fieldKey": "ingredients",
      "expectedText": "●配料：水、白砂糖、...",
      "goldenBoundingBox": { "left": 0, "top": 0, "width": 1, "height": 1 }
    }
  ]
}
```

字段说明：

- `sampleSlug`：样本 ID，必须与文件名 `{sampleSlug}.sample.json` 一致
- `imageFile`：配对图片名，默认 `{sampleSlug}.png`，与 JSON 同目录
- `tags`：样本级分桶标签（产品系列、场景等）
- `fields[]`：按图上可见区域拆分的字段列表
  - `fieldKey`：字段语义（如 `ingredients`、`standard_and_storage`）
  - `expectedText`：核对期望值，换行用 `\n`，需与图上排版一致
  - `goldenVisibleText`：可选，默认同 `expectedText`
  - `goldenBoundingBox`：PNG 像素坐标；纯 PASS 测评可先用占位 `{0,0,1,1}`，FAIL/REVIEW 负例需标真实区域
  - `expectedStatus`：可选，默认 `PASS`
  - `comparisonRule`：可选，默认 `verbatim_match`

编译后每条 field 会变成 `manifest.json` 里的一条记录，`sampleId` 形如 `{slug}_{fieldKey}_pass`。

## 新增样本流程

1. 把背标 PNG 放进 `samples/{slug}.png`
2. 新建 `samples/{slug}.sample.json`，按区域填写 `fields`
3. 对照图片校对 `expectedText` 的换行与标点
4. 运行 `./scripts/compile_eval_manifest.sh`
5. 运行 `./scripts/run_agent_vlm_prompt_eval.sh` 做识别抽查

## 维护规则

1. **只维护 PNG + sample JSON**；`manifest.json` 由编译脚本生成。
2. `expectedText` 必须按图上真实排版维护，禁止脚本批量改写 golden 文字。
3. 改 PNG 分辨率后，需同步更新各字段 `goldenBoundingBox`。
4. `tags` 用于分桶统计；新增场景先定 tag 再入库。
5. 一条背标图可拆多个 `fieldKey`，每个字段对应图上的一块可见文字区域。
6. 若样本专门验证字符混淆，请补标签：`confusion_0O`、`confusion_1Il`、`confusion_5S`、`confusion_2Z`、`confusion_8B`。

## manifest 字段说明（编译产物）

- `sampleId`：稳定 ID
- `imagePath`：相对仓库根目录的图片路径
- `fieldKey`：字段语义
- `goldenVisibleText`：图片上可见文字的 golden
- `expectedText`：核对期望值
- `comparisonRule`：当前固定 `verbatim_match`
- `expectedStatus`：`PASS` / `FAIL` / `REVIEW`
- `goldenBoundingBox`：字段区域 bbox（PNG 像素坐标）
- `tags`：分桶标签

## 可选：从 SVG 入库（历史路径）

若手头有 SVG + 契约 bbox，仍可用 `ingest_svg_eval_sample.sh` 生成 PNG 和字段 bbox，再导出为 `*.sample.json` 后走 PNG+JSON 流程。日常维护以 **PNG + sample JSON** 为准。
