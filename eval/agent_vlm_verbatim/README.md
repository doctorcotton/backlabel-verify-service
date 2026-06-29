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

打开 [LangSmith](https://smith.langchain.com) → 对应 Project → 按 metadata 中的 `sampleId` 过滤 trace。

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
