from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.data.agent_provider_registry import (
    AgentOcrProviderRegistry,
)
from backlabel_verify_service.domain.models import (
    ComparisonRule,
    ExpectedFieldInput,
    PipelineProfile,
)
from tests.support import (
    RecordingExpectedFieldProvider,
    StubFieldWorkflowRuntime,
    build_test_service,
)


async def test_build_default_only_exposes_agent_block_vlm_capability() -> None:
    service = VerificationApplicationService.build_default()
    expected_providers = [client.provider_name for client in AgentOcrProviderRegistry().list_clients()]

    capabilities = service.list_pipeline_capabilities()
    assert capabilities[0]["pipelineProfile"] == "agent_block_vlm"
    assert [provider["name"] for provider in capabilities[0]["providers"]] == expected_providers
    assert all("baseUrl" not in provider and "apiKey" not in provider for provider in capabilities[0]["providers"])


async def test_submit_verification_task_accepts_inline_expected_fields() -> None:
    service = build_test_service()

    task = await service.submit_verification_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.EXACT_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        expected_full_text=None,
        document_id="doc-pass",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.pipeline_profile.value == "agent_block_vlm"
    assert finished_task.transcription is not None
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].actual_text == "饮用水，白砂糖"
    assert finished_task.verification.items[0].status == "REVIEW"


async def test_build_agent_field_eval_enables_agent_verification_task() -> None:
    service = VerificationApplicationService.build_agent_field_eval(
        field_workflow_runtime=StubFieldWorkflowRuntime()
    )

    task = await service.submit_agent_verification_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        expected_fields=[
            ExpectedFieldInput(
                field_key="ingredients",
                expected_text="饮用水，白砂糖",
                comparison_rule=ComparisonRule.VERBATIM_MATCH,
                required=True,
                review_confidence_threshold=0.6,
            )
        ],
        document_id="agent-eval",
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.verification is not None
    assert finished_task.verification.items[0].recognized_text == "饮用水，白砂糖"


async def test_run_verification_benchmark_returns_comparable_pipeline_field_results() -> None:
    expected_field_provider = RecordingExpectedFieldProvider()
    service = build_test_service(
        expected_field_provider=expected_field_provider,
        field_workflow_runtime=StubFieldWorkflowRuntime(),
        enable_agent_field_runtime=True,
    )

    result = await service.run_verification_benchmark(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-template",
        template_id="template-001",
        pipeline_profiles=[PipelineProfile.AGENT_VLM_ONLY, PipelineProfile.AGENT_BLOCK_VLM],
        debug=True,
    )

    assert expected_field_provider.calls == [("doc-template", "template-001")]
    assert [item.pipeline_profile.value for item in result.pipeline_results] == [
        "agent_vlm_only",
        "agent_block_vlm",
    ]
    assert result.field_comparisons[0].field_key == "ingredients"
    assert [item.pipeline_profile.value for item in result.field_comparisons[0].pipeline_items] == [
        "agent_vlm_only",
        "agent_block_vlm",
    ]
    assert [item.field_result.status.value for item in result.field_comparisons[0].pipeline_items] == [
        "PASS",
        "REVIEW",
    ]
