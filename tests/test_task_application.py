from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import PipelineProfile


async def test_ocr_then_llm_task_keeps_ocr_and_llm_text() -> None:
    service = VerificationApplicationService.build_default()

    task = await service.submit_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        document_id="doc-pass",
        pipeline_profile=PipelineProfile.OCR_THEN_LLM,
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.report is not None
    assert finished_task.report.pipeline_profile == "ocr_then_llm"
    assert finished_task.report.items[0].ocr_raw_text == "饮用水，白砂唐"
    assert finished_task.report.items[0].llm_corrected_text == "饮用水，白砂糖"


async def test_vlm_only_task_exposes_artifacts() -> None:
    service = VerificationApplicationService.build_default()

    task = await service.submit_task(
        filename="sample.svg",
        file_bytes=b"<svg />",
        document_id="doc-low-confidence",
        pipeline_profile=PipelineProfile.VLM_ONLY,
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    artifacts = await service.list_artifacts(task.task_id)

    assert [artifact.stage_name for artifact in artifacts] == [
        "source_file",
        "rasterized_image",
        "backlabel_roi",
        "canonical_extraction",
        "verification_report",
    ]
