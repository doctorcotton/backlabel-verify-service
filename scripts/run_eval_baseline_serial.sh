#!/usr/bin/env bash
# 串行基线测评（concurrency=1），用于与优化 preset 前后对比墙钟 / token / 准确率。
# 需配置 VLM API Key；可选 LangSmith profiling。
set -euo pipefail

mkdir -p eval/agent_vlm_verbatim/reports
OUTPUT="${1:-eval/agent_vlm_verbatim/reports/baseline-serial-$(date +%Y%m%d-%H%M%S).json}"

if [[ -x ./scripts/run_qwen_agent_vlm_prompt_eval.sh ]]; then
  exec ./scripts/run_qwen_agent_vlm_prompt_eval.sh -- --concurrency 1 --output "$OUTPUT"
fi

exec ./scripts/run_agent_vlm_prompt_eval.sh --concurrency 1 --output "$OUTPUT"
