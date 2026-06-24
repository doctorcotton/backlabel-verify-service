#!/usr/bin/env bash

set -euo pipefail

# 将 SVG 背标入库测评集：渲染高分辨率 PNG，并生成/更新 eval/agent_vlm_verbatim/manifest.json
exec uv run python -m backlabel_verify_service.eval.ingest_svg_eval_sample "$@"
