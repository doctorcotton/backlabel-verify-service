from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


def test_histogram_buckets_follow_prometheus_cumulative_semantics() -> None:
    recorder = InMemoryTelemetryRecorder()

    recorder.record_provider_stage(
        pipeline_profile="ocr_only",
        provider_name="mock-ocr",
        stage_name="ocr_extraction",
        status="succeeded",
        duration_ms=7.0,
    )

    metrics_text = recorder.render_metrics()

    assert 'backlabel_verify_provider_duration_ms_bucket{pipeline_profile="ocr_only",provider_name="mock-ocr",stage_name="ocr_extraction",status="succeeded",le="5"} 0' in metrics_text
    assert 'backlabel_verify_provider_duration_ms_bucket{pipeline_profile="ocr_only",provider_name="mock-ocr",stage_name="ocr_extraction",status="succeeded",le="10"} 1' in metrics_text
    assert 'backlabel_verify_provider_duration_ms_bucket{pipeline_profile="ocr_only",provider_name="mock-ocr",stage_name="ocr_extraction",status="succeeded",le="25"} 1' in metrics_text
