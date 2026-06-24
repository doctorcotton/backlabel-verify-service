#!/usr/bin/env bash

set -euo pipefail

# 这个脚本只负责把本地 Qwen 环境变量映射到现有 OpenAI 兼容测试链路。
if [[ -z "${QWEN_API_KEY:-}" ]]; then
  echo "缺少 QWEN_API_KEY，请先在本机环境变量里配置。" >&2
  exit 1
fi

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export RUN_REAL_FILE="${RUN_REAL_FILE:-1}"
export OPENAI_API_KEY="${QWEN_API_KEY}"
export OPENAI_BASE_URL="${QWEN_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
export OPENAI_MODEL="${QWEN_MODEL:-qwen3.7-plus}"
export OPENAI_API_MODE="${OPENAI_API_MODE:-chat_completions}"
export OPENAI_TIMEOUT_SECONDS="${QWEN_TIMEOUT_SECONDS:-120}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"

# 不传命令时，默认直接跑真实样本的 Qwen 视觉后处理专项测试。
if [[ "$#" -eq 0 ]]; then
  set -- uv run pytest tests/integration/test_real_svg_openai_postprocess.py -v -s
fi

exec "$@"
