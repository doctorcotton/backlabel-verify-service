#!/usr/bin/env bash

set -euo pipefail

# 从 samples/*.sample.json + 配对 PNG 编译 eval/agent_vlm_verbatim/manifest.json
exec uv run python -m backlabel_verify_service.eval.compile_eval_manifest "$@"
