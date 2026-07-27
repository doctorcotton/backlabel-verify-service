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


def test_pi_runtime_metrics_are_exported_without_business_text() -> None:
    recorder = InMemoryTelemetryRecorder()

    recorder.record_pi_runtime_event(
        event_name="tool_call",
        status="succeeded",
        capability="blocks.recognize",
        implementation_id="python-provider-fanout",
        duration_ms=12.0,
        cache_hit=True,
    )
    recorder.record_pi_runtime_event(
        event_name="model_turn_lease_wait",
        status="succeeded",
        value=3.0,
    )
    recorder.record_pi_runtime_event(
        event_name="model_tokens",
        status="observed",
        value=42,
    )

    metrics_text = recorder.render_metrics()

    assert "backlabel_pi_runtime_events_total" in metrics_text
    assert "backlabel_pi_tool_calls_total" in metrics_text
    assert "backlabel_pi_tool_duration_ms_count" in metrics_text
    assert "backlabel_pi_provider_lease_wait_ms_count" in metrics_text
    assert "backlabel_pi_model_tokens_total" in metrics_text
