#!/usr/bin/env bash

set -euo pipefail

# agent_vlm_only prompt 测评：读取 eval/agent_vlm_verbatim 人工维护的测评集，调用真实 VLM。
if [[ -z "${AGENT_MANAGER_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "缺少 AGENT_MANAGER_API_KEY 或 OPENAI_API_KEY，请先配置 agent 环境。" >&2
  exit 1
fi

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"
export EVAL_BENCHMARK_CONCURRENCY="${EVAL_BENCHMARK_CONCURRENCY:-3}"
export AGENT_REGION_DETECT_CACHE_DIR="${AGENT_REGION_DETECT_CACHE_DIR:-eval/.cache/region-detect}"
export AGENT_OCR_CACHE_DIR="${AGENT_OCR_CACHE_DIR:-eval/.cache/ocr}"

exec uv run python -m backlabel_verify_service.eval.run_agent_vlm_prompt_eval "$@"
