#!/usr/bin/env bash

set -euo pipefail

# agent_vlm_only prompt 测评（阿里云 Qwen 专跑）：单 qwen OCR provider + chat_completions。
# 开启 LangSmith profiling：uv sync --extra observability && export LANGSMITH_TRACING=true LANGSMITH_API_KEY=...
if [[ -z "${QWEN_API_KEY:-}" && -z "${AGENT_MANAGER_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "缺少 QWEN_API_KEY / AGENT_MANAGER_API_KEY / OPENAI_API_KEY，请先配置 Qwen 环境。" >&2
  exit 1
fi

QWEN_BASE_URL="${QWEN_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
QWEN_MODEL="${QWEN_MODEL:-qwen3.7-plus}"
QWEN_LOCATOR_MODEL="${QWEN_LOCATOR_MODEL:-qwen-vl-plus}"
QWEN_API_KEY="${QWEN_API_KEY:-${AGENT_MANAGER_API_KEY:-${OPENAI_API_KEY}}}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export OPENAI_API_KEY="${QWEN_API_KEY}"
export OPENAI_BASE_URL="${QWEN_BASE_URL}"
export OPENAI_MODEL="${QWEN_MODEL}"
export OPENAI_API_MODE="${OPENAI_API_MODE:-${QWEN_API_MODE:-chat_completions}}"
export OPENAI_TIMEOUT_SECONDS="${OPENAI_TIMEOUT_SECONDS:-${QWEN_TIMEOUT_SECONDS:-120}}"

export AGENT_MANAGER_API_KEY="${QWEN_API_KEY}"
export AGENT_MANAGER_BASE_URL="${QWEN_BASE_URL}"
export AGENT_MANAGER_MODEL="${QWEN_MODEL}"
export AGENT_MANAGER_API_MODE="${AGENT_MANAGER_API_MODE:-${QWEN_API_MODE:-chat_completions}}"
export AGENT_MANAGER_TIMEOUT_SECONDS="${AGENT_MANAGER_TIMEOUT_SECONDS:-${QWEN_TIMEOUT_SECONDS:-120}}"

export AGENT_REFEREE_API_KEY="${QWEN_API_KEY}"
export AGENT_REFEREE_BASE_URL="${QWEN_BASE_URL}"
export AGENT_REFEREE_MODEL="${QWEN_MODEL}"
export AGENT_REFEREE_API_MODE="${AGENT_REFEREE_API_MODE:-${QWEN_API_MODE:-chat_completions}}"
export AGENT_REFEREE_TIMEOUT_SECONDS="${AGENT_REFEREE_TIMEOUT_SECONDS:-${QWEN_TIMEOUT_SECONDS:-120}}"

export AGENT_DISABLE_THINKING="${AGENT_DISABLE_THINKING:-1}"
export AGENT_DETECT_MAX_SIDE="${AGENT_DETECT_MAX_SIDE:-1600}"
export AGENT_LOCATOR_IMAGE_DETAIL="${AGENT_LOCATOR_IMAGE_DETAIL:-low}"
export AGENT_MAX_OCR_CANDIDATES="${AGENT_MAX_OCR_CANDIDATES:-1}"
export AGENT_OCR_CROP_MAX_SIDE="${AGENT_OCR_CROP_MAX_SIDE:-2048}"
export AGENT_OCR_MAX_OUTPUT_TOKENS="${AGENT_OCR_MAX_OUTPUT_TOKENS:-1024}"
export AGENT_MAX_LOCATE_CANDIDATES="${AGENT_MAX_LOCATE_CANDIDATES:-1}"
export AGENT_OCR_IMAGE_DETAIL="${AGENT_OCR_IMAGE_DETAIL:-auto}"
export EVAL_BENCHMARK_CONCURRENCY="${EVAL_BENCHMARK_CONCURRENCY:-3}"
export AGENT_REGION_DETECT_CACHE_DIR="${AGENT_REGION_DETECT_CACHE_DIR:-eval/.cache/region-detect}"
export AGENT_OCR_CACHE_DIR="${AGENT_OCR_CACHE_DIR:-eval/.cache/ocr}"

export AGENT_LOCATOR_API_KEY="${QWEN_API_KEY}"
export AGENT_LOCATOR_BASE_URL="${QWEN_BASE_URL}"
export AGENT_LOCATOR_MODEL="${QWEN_LOCATOR_MODEL}"
export AGENT_LOCATOR_API_MODE="${AGENT_MANAGER_API_MODE:-${QWEN_API_MODE:-chat_completions}}"

export AGENT_OCR_PROVIDER_SPECS="$(python3 - <<EOF
import json
print(json.dumps([
  {
    "name": "qwen",
    "baseUrl": "${QWEN_BASE_URL}",
    "apiKey": "${QWEN_API_KEY}",
    "model": "${QWEN_MODEL}",
    "apiMode": "chat_completions",
  }
], ensure_ascii=False))
EOF
)"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"

mkdir -p eval/agent_vlm_verbatim/reports

if [[ "$#" -gt 0 && "$1" == "python3" ]]; then
  exec "$@"
fi

if [[ "$#" -eq 0 ]]; then
  set -- --output "eval/agent_vlm_verbatim/reports/qwen-$(date +%Y%m%d-%H%M%S).json"
fi

exec ./scripts/run_agent_vlm_prompt_eval.sh "$@"
