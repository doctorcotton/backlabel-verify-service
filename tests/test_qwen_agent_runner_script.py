from __future__ import annotations

import os
import subprocess
from pathlib import Path

QWEN_AGENT_EVAL_SCRIPT_PATH = Path("scripts/run_qwen_agent_vlm_prompt_eval.sh")


def test_qwen_agent_eval_script_maps_qwen_env_and_single_provider() -> None:
    result = subprocess.run(
        [
            "bash",
            str(QWEN_AGENT_EVAL_SCRIPT_PATH),
            "python3",
            "-c",
            (
                "import json, os; "
                "print(os.environ['AGENT_MANAGER_API_MODE']); "
                "print(os.environ['AGENT_REFEREE_API_MODE']); "
                "print(os.environ['AGENT_DISABLE_THINKING']); "
                "specs=json.loads(os.environ['AGENT_OCR_PROVIDER_SPECS']); "
                "print(specs[0]['name']); "
                "print(specs[0]['baseUrl']); "
                "print(specs[0]['model']); "
                "print(specs[0]['apiMode'])"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        env={
            **os.environ,
            "QWEN_API_KEY": "qwen-key-for-test",
            "QWEN_BASE_URL": "https://dashscope.example.test/compatible-mode/v1",
            "QWEN_MODEL": "qwen-test-model",
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "chat_completions",
        "chat_completions",
        "1",
        "qwen",
        "https://dashscope.example.test/compatible-mode/v1",
        "qwen-test-model",
        "chat_completions",
    ]
