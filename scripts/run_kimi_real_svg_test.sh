#!/usr/bin/env bash

set -euo pipefail

# 这个脚本只负责把本地 Kimi 环境变量映射到现有 OpenAI 兼容测试链路。
if [[ -z "${KIMI_API_KEY:-}" ]]; then
  echo "缺少 KIMI_API_KEY，请先在本机环境变量里配置。" >&2
  exit 1
fi

export RUN_REAL_FILE="${RUN_REAL_FILE:-1}"
export OPENAI_API_KEY="${KIMI_API_KEY}"
export OPENAI_BASE_URL="${KIMI_BASE_URL:-https://api.moonshot.cn/v1}"
export OPENAI_MODEL="${KIMI_MODEL:-kimi-k2.6}"
export OPENAI_API_MODE="${OPENAI_API_MODE:-chat_completions}"
export OPENAI_TIMEOUT_SECONDS="${KIMI_TIMEOUT_SECONDS:-120}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"

# 不传命令时，默认直接跑真实样本的 Kimi 视觉后处理专项测试。
if [[ "$#" -eq 0 ]]; then
  set -- uv run pytest tests/integration/test_real_svg_openai_postprocess.py -v -s
fi

exec "$@"
