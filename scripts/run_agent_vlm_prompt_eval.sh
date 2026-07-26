#!/usr/bin/env bash

set -euo pipefail

# agent_vlm_only prompt 测评：配置完整性由 CLI preflight 统一校验。

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"
export EVAL_BENCHMARK_CONCURRENCY="${EVAL_BENCHMARK_CONCURRENCY:-3}"
export AGENT_REGION_DETECT_CACHE_DIR="${AGENT_REGION_DETECT_CACHE_DIR:-eval/.cache/region-detect}"
export AGENT_OCR_CACHE_DIR="${AGENT_OCR_CACHE_DIR:-eval/.cache/ocr}"

exec uv run python -m backlabel_verify_service.eval.run_agent_vlm_prompt_eval "$@"
