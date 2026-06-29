from __future__ import annotations

import os
import subprocess
from pathlib import Path


SCRIPT_PATH = Path("scripts/run_kimi_real_svg_test.sh")
QWEN_SCRIPT_PATH = Path("scripts/run_qwen_real_svg_test.sh")
QWEN_AGENT_EVAL_SCRIPT_PATH = Path("scripts/run_qwen_agent_vlm_prompt_eval.sh")


def test_kimi_runner_script_maps_kimi_env_to_openai_env() -> None:
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT_PATH),
            "python3",
            "-c",
            (
                "import os; "
                "print(os.environ['OPENAI_API_KEY']); "
                "print(os.environ['OPENAI_BASE_URL']); "
                "print(os.environ['OPENAI_MODEL']); "
                "print(os.environ['OPENAI_API_MODE']); "
                "print(os.environ['OPENAI_TIMEOUT_SECONDS']); "
                "print(os.environ['RUN_REAL_FILE']); "
                "print(os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'])"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        env={
            **os.environ,
            "KIMI_API_KEY": "kimi-key-for-test",
            "KIMI_BASE_URL": "https://kimi.example.test/v1",
            "KIMI_MODEL": "kimi-test-model",
            "KIMI_TIMEOUT_SECONDS": "150",
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "kimi-key-for-test",
        "https://kimi.example.test/v1",
        "kimi-test-model",
        "chat_completions",
        "150",
        "1",
        "True",
    ]


def test_kimi_runner_script_uses_kimi_defaults_when_optional_env_missing() -> None:
    result = subprocess.run(
        [
            "bash",
            str(SCRIPT_PATH),
            "python3",
            "-c",
            (
                "import os; "
                "print(os.environ['OPENAI_BASE_URL']); "
                "print(os.environ['OPENAI_MODEL']); "
                "print(os.environ['OPENAI_TIMEOUT_SECONDS']); "
                "print(os.environ['UV_CACHE_DIR'])"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        env={
            **os.environ,
            "KIMI_API_KEY": "kimi-key-for-test",
        },
    )

    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[:3] == [
        "https://api.moonshot.cn/v1",
        "kimi-k2.6",
        "120",
    ]
    assert lines[3].endswith("/uv") or lines[3] == "/tmp/uv-cache"


def test_qwen_runner_script_maps_qwen_env_to_openai_env() -> None:
    result = subprocess.run(
        [
            "bash",
            str(QWEN_SCRIPT_PATH),
            "python3",
            "-c",
            (
                "import os; "
                "print(os.environ['OPENAI_API_KEY']); "
                "print(os.environ['OPENAI_BASE_URL']); "
                "print(os.environ['OPENAI_MODEL']); "
                "print(os.environ['OPENAI_API_MODE']); "
                "print(os.environ['OPENAI_TIMEOUT_SECONDS']); "
                "print(os.environ['RUN_REAL_FILE']); "
                "print(os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'])"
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
            "QWEN_TIMEOUT_SECONDS": "180",
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "qwen-key-for-test",
        "https://dashscope.example.test/compatible-mode/v1",
        "qwen-test-model",
        "chat_completions",
        "180",
        "1",
        "True",
    ]


def test_qwen_runner_script_uses_qwen_defaults_when_optional_env_missing() -> None:
    result = subprocess.run(
        [
            "bash",
            str(QWEN_SCRIPT_PATH),
            "python3",
            "-c",
            (
                "import os; "
                "print(os.environ['OPENAI_BASE_URL']); "
                "print(os.environ['OPENAI_MODEL']); "
                "print(os.environ['OPENAI_TIMEOUT_SECONDS']); "
                "print(os.environ['UV_CACHE_DIR'])"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent.parent,
        env={
            **os.environ,
            "QWEN_API_KEY": "qwen-key-for-test",
        },
    )

    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[:3] == [
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "qwen3.7-plus",
        "120",
    ]
    assert lines[3].endswith("/uv") or lines[3] == "/tmp/uv-cache"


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
