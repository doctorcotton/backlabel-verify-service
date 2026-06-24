from pathlib import Path

from backlabel_verify_service.eval.agent_vlm_verbatim_benchmark import (
    DEFAULT_EVAL_MANIFEST_PATH,
    load_benchmark_manifest,
    validate_live_samples,
)


def test_eval_manifest_loads_and_samples_are_real_images() -> None:
    samples = load_benchmark_manifest(DEFAULT_EVAL_MANIFEST_PATH)
    assert samples
    errors = validate_live_samples(samples)
    assert not errors, errors


def test_fixture_manifest_loads() -> None:
    samples = load_benchmark_manifest(Path("tests/fixtures/agent_vlm_verbatim/manifest.json"))
    assert len(samples) >= 7
