from backlabel_verify_service.observability.telemetry import InMemoryTelemetryRecorder


def test_histogram_buckets_follow_prometheus_cumulative_semantics() -> None:
    recorder = InMemoryTelemetryRecorder()

    recorder.record_provider_stage(
        trace_id="trace-1",
        task_id="task-1",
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


def test_queue_metric_is_exported() -> None:
    recorder = InMemoryTelemetryRecorder()

    recorder.record_task_queued(pipeline_profile="ocr_only", status="queued")
    recorder.record_task_queue_state(pipeline_profile="ocr_only", queue_depth=3, rejected_count=2)

    metrics_text = recorder.render_metrics()

    assert 'backlabel_verify_task_queue_total{pipeline_profile="ocr_only",status="queued"} 1.0' in metrics_text
    assert 'backlabel_verify_task_queue_depth{pipeline_profile="ocr_only"} 3.0' in metrics_text
    assert 'backlabel_verify_task_queue_rejected{pipeline_profile="ocr_only"} 2.0' in metrics_text
