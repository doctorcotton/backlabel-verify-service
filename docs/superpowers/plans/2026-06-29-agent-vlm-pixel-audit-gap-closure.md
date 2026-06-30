# Agent VLM Pixel Audit Gap Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 补齐 `agent_vlm_only` 像素级反幻觉裁决方案的剩余 gap，让配置、判定粒度、真实样本评测和真实 provider 验证与原 plan 对齐。

**Architecture:** 继续沿用现有字段级 `agent_vlm_only` 主链，不改 `/api/v1/agent-verifications` 外部合同。补齐点分成四层：provider capability 与确定性请求、ASCII run 级歧义判定、真实样本标签与评测数据、真实 provider 验证脚本与验收口径。

**Tech Stack:** Python 3.13, FastAPI, httpx, Pillow, pytest, uv, OpenAI-compatible chat completions / responses APIs

---

### Task 1: 补齐 provider capability 与确定性请求语义

**Files:**
- Modify: `src/backlabel_verify_service/data/agent_provider_registry.py`
- Modify: `src/backlabel_verify_service/data/openai_compatible_vision_client.py`
- Modify: `src/backlabel_verify_service/data/cached_vision_model_client.py`
- Modify: `src/backlabel_verify_service/data/agent_env_config.py`
- Modify: `.env.agents.example`
- Test: `tests/data/test_agent_provider_registry.py`
- Test: `tests/data/test_text_post_processors.py`
- Test: `tests/data/test_cached_vision_model_client.py`

- [ ] **Step 1: 先补失败测试，锁定 capability 与 deterministic 预期**

```python
def test_agent_provider_registry_reads_logprob_capability_from_specs() -> None:
    payload = '[{"name":"vllm_a","baseUrl":"http://x/v1","apiKey":"k","model":"m","apiMode":"chat_completions","supportsLogprobs":true}]'
    ...
    assert registry.list_clients()[0].supports_logprobs is True


async def test_openai_compatible_vision_model_client_sets_temperature_zero_for_responses(monkeypatch) -> None:
    ...
    assert sent_payload["temperature"] == 0


def test_cached_vision_model_client_round_trips_supports_logprobs_and_request_id(tmp_path: Path) -> None:
    ...
    assert loaded.supports_logprobs is True
    assert loaded.request_id == "req-1"
```

- [ ] **Step 2: 跑单测确认当前失败**

Run:

```bash
uv run python -m pytest \
  tests/data/test_agent_provider_registry.py \
  tests/data/test_text_post_processors.py \
  tests/data/test_cached_vision_model_client.py -q
```

Expected: 新增断言失败，提示 `supports_logprobs` / `temperature` / cache round-trip 未完成。

- [ ] **Step 3: 实现显式 capability 与 responses 模式的确定性参数**

```python
@dataclass(slots=True, frozen=True)
class AgentProviderSpec:
    ...
    supports_logprobs: bool = False


payload = {
    "model": self._model,
    "input": [...],
    "text": {...},
    "temperature": 0,
}


if enable_logprobs and not provider_supports_logprobs:
    allow_logprob_fallback = False
```

实现要求：
- `AGENT_OCR_PROVIDER_SPECS` 支持 `supportsLogprobs`
- 默认自动装配的 `vllm_a` / `vllm_b` 仍默认 `supports_logprobs=False`
- `chat_completions` 只有在 spec 明确声明支持时才主动发 `logprobs/top_logprobs`
- `responses` 请求显式带 `temperature=0`
- cache 继续持久化 `supports_logprobs` / `request_id` / `token_logprobs`

- [ ] **Step 4: 回归测试**

Run:

```bash
uv run python -m pytest \
  tests/data/test_agent_provider_registry.py \
  tests/data/test_text_post_processors.py \
  tests/data/test_cached_vision_model_client.py -q
```

Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add \
  src/backlabel_verify_service/data/agent_provider_registry.py \
  src/backlabel_verify_service/data/openai_compatible_vision_client.py \
  src/backlabel_verify_service/data/cached_vision_model_client.py \
  src/backlabel_verify_service/data/agent_env_config.py \
  .env.agents.example \
  tests/data/test_agent_provider_registry.py \
  tests/data/test_text_post_processors.py \
  tests/data/test_cached_vision_model_client.py
git commit -m "feat: 补齐像素审计 provider capability 与确定性请求"
```

### Task 2: 把歧义升级从“字符组粗扫”收细到“ASCII run 精确定位”

**Files:**
- Modify: `src/backlabel_verify_service/application/field_ambiguity_audit_service.py`
- Modify: `src/backlabel_verify_service/data/glyph_window_localizer.py`
- Test: `tests/application/test_field_ambiguity_audit_service.py`
- Test: `tests/data/test_glyph_window_localizer.py`

- [ ] **Step 1: 先写失败测试，锁定 run 级行为**

```python
async def test_field_ambiguity_audit_service_marks_only_the_ambiguous_ascii_run() -> None:
    result, _ = await service.audit_provider_result(
        text="商品编码 A0B1 / COOL",
        token_logprobs=[...],  # 只让 A0B1 这段低 margin
        ...
    )
    assert [flag["charIndex"] for flag in result.audit_flags] == [5]


async def test_projection_glyph_window_localizer_keeps_space_positions_stable() -> None:
    windows = await localizer.localize(text="A0 B1", ...)
    assert [window.char_index for window in windows] == [0, 1, 3, 4]
```

- [ ] **Step 2: 跑测试确认当前实现会误扫整组字符**

Run:

```bash
uv run python -m pytest \
  tests/application/test_field_ambiguity_audit_service.py \
  tests/data/test_glyph_window_localizer.py -q
```

Expected: FAIL，当前逻辑会把同混淆组的其它字符一起打旗。

- [ ] **Step 3: 实现 run 级歧义定位**

```python
def _collect_ascii_runs(text: str) -> list[AsciiRun]:
    ...


def _map_token_candidates_to_run(...):
    # 只把低 margin token 绑定到对应 run，不把整段文本同组字符全部升级
    ...
```

实现要求：
- 只对 ASCII-dominant run 建立索引，不对全字段做同组广播
- token 非单字符但命中混淆组时，只升级它所在 run
- `segmentation_fallback` 保留，但事件要带 `runStart` / `runEnd`

- [ ] **Step 4: 跑回归**

Run:

```bash
uv run python -m pytest \
  tests/application/test_field_ambiguity_audit_service.py \
  tests/data/test_glyph_window_localizer.py -q
```

Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add \
  src/backlabel_verify_service/application/field_ambiguity_audit_service.py \
  src/backlabel_verify_service/data/glyph_window_localizer.py \
  tests/application/test_field_ambiguity_audit_service.py \
  tests/data/test_glyph_window_localizer.py
git commit -m "feat: 收细像素审计到 ascii run 级定位"
```

### Task 3: 把真实样本的 confusion 标签补齐，让评测指标真正可用

**Files:**
- Modify: `eval/agent_vlm_verbatim/samples/qingning_sugar_backlabel.sample.json`
- Modify: `eval/agent_vlm_verbatim/samples/baola_bear_npj_classic_v2.sample.json`
- Modify: `eval/agent_vlm_verbatim/manifest.json`
- Modify: `eval/agent_vlm_verbatim/README.md`

- [ ] **Step 1: 先确认当前 manifest 没有 `confusion_*` 标签**

Run:

```bash
uv run python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("eval/agent_vlm_verbatim/manifest.json").read_text())
print(sorted({tag for item in data for tag in item.get("tags", []) if tag.startswith("confusion_")}))
PY
```

Expected: `[]`

- [ ] **Step 2: 人工对图核定标签并修改 sample JSON**

```json
{
  "sampleSlug": "qingning_sugar_backlabel",
  "tags": [
    "qingning",
    "sugar_version",
    "confusion_0O",
    "confusion_1Il"
  ]
}
```

执行要求：
- 只给真实存在混淆风险的样本加标签，不能为了凑指标乱贴
- 优先在 `qingning_sugar_backlabel.sample.json` 标 `confusion_0O` / `confusion_1Il`
- 如果 `baola_bear_npj_classic_v2.sample.json` 的 `LG-BLX-NPJ-YW-330-ZH-2.0` 等字段确实存在 `0/O` 或 `1/I/l` 风险，再补相应标签
- 改完后重新编译 `manifest.json`

- [ ] **Step 3: 重新生成 manifest**

Run:

```bash
./scripts/compile_eval_manifest.sh
```

Expected: `eval/agent_vlm_verbatim/manifest.json` 更新，包含至少一个 `confusion_*` tag。

- [ ] **Step 4: 验证标签已进入 manifest**

Run:

```bash
uv run python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("eval/agent_vlm_verbatim/manifest.json").read_text())
print(sorted({tag for item in data for tag in item.get("tags", []) if tag.startswith("confusion_")}))
PY
```

Expected: 至少输出 `['confusion_0O', 'confusion_1Il']`

- [ ] **Step 5: 提交**

```bash
git add \
  eval/agent_vlm_verbatim/samples/qingning_sugar_backlabel.sample.json \
  eval/agent_vlm_verbatim/samples/baola_bear_npj_classic_v2.sample.json \
  eval/agent_vlm_verbatim/manifest.json \
  eval/agent_vlm_verbatim/README.md
git commit -m "chore: 补齐像素审计 confusion 评测标签"
```

### Task 4: 跑一次真实 provider 验证，确认 logprobs/fallback 与评测口径一致

**Files:**
- Modify: `scripts/run_qwen_agent_vlm_prompt_eval.sh`
- Modify: `scripts/run_agent_vlm_prompt_eval.sh`
- Modify: `tests/test_kimi_runner_script.py`
- Output: `eval/agent_vlm_verbatim/reports/qwen-*.json`

- [ ] **Step 1: 先补脚本级测试，锁定新 env 映射**

```python
def test_qwen_agent_eval_script_exports_supports_logprobs_flag() -> None:
    ...
    assert "supportsLogprobs" in exported_provider_specs
```

- [ ] **Step 2: 改脚本，让 Qwen 专跑显式声明 capability**

```bash
export AGENT_OCR_PROVIDER_SPECS='[
  {
    "name": "qwen",
    "baseUrl": "...",
    "apiKey": "...",
    "model": "...",
    "apiMode": "chat_completions",
    "supportsLogprobs": true
  }
]'
```

- [ ] **Step 3: 跑脚本测试**

Run:

```bash
uv run python -m pytest tests/test_kimi_runner_script.py -q
```

Expected: PASS

- [ ] **Step 4: 跑一次真实 Qwen prompt eval**

Run:

```bash
./scripts/run_qwen_agent_vlm_prompt_eval.sh \
  --output eval/agent_vlm_verbatim/reports/qwen-pixel-audit-$(date +%Y%m%d-%H%M%S).json
```

Expected:
- 脚本退出码为 0 或只因识别失败退出 1，不应因 `logprobs unsupported` 直接崩
- 报告里存在 `ambiguityTriggerRate` / `ambiguityResolvedRate` / `perConfusionPairAccuracy`
- `stageBreakdownMs` 中如遇 provider 不支持 `logprobs`，能看到 scan skipped，而不是 task failed

- [ ] **Step 5: 记录验收结果并提交脚本变更**

```bash
git add \
  scripts/run_qwen_agent_vlm_prompt_eval.sh \
  scripts/run_agent_vlm_prompt_eval.sh \
  tests/test_kimi_runner_script.py
git commit -m "test: 补齐像素审计真实 provider 验证脚本"
```

## Self-Review

- 覆盖性：本计划只处理当前已确认的 4 个 gap，不再改 block/PDF 主线。
- 占位词检查：无 `TODO/TBD/implement later`。
- 类型一致性：统一使用 `supports_logprobs`、`token_logprobs`、`raw_recognized_text`、`audit_flags`、`pixel_refine_events`。
