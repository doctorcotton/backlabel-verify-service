
import io

from PIL import Image

from backlabel_verify_service.application.models import TaskKind
from backlabel_verify_service.application.service import VerificationApplicationService
from backlabel_verify_service.domain.models import ConsensusStatus
from tests.support import StubVisionModelClient, build_test_service


def _build_png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (160, 90), color="white").save(output, format="PNG")
    return output.getvalue()


async def test_default_consensus_uses_full_image_seed_without_local_ocr() -> None:
    vision_clients = [
        StubVisionModelClient(
            f"vision-provider-{index}",
            ['{"text":"净含量：600mL","confidence":0.97}'],
        )
        for index in range(3)
    ]
    service = VerificationApplicationService.build_default(
        consensus_vision_clients=vision_clients,
    )

    task = await service.submit_consensus_transcription_task(
        filename="sample.png",
        file_bytes=_build_png_bytes(),
        content_type="image/png",
        document_id="doc-full-image-consensus",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.consensus_transcription is not None
    assert finished_task.consensus_transcription.summary.total_block_count == 1
    assert finished_task.consensus_transcription.blocks[0].final_text == "净含量：600mL"
    assert all(len(client.requests) == 1 for client in vision_clients)


async def test_consensus_transcription_task_uses_majority_without_recheck_for_non_key_mismatch() -> None:
    service = build_test_service(
        consensus_vision_clients=[
            StubVisionModelClient("vllm_a", ['{"text":"净含量：600mL","confidence":0.97}']),
            StubVisionModelClient("vllm_b", ['{"text":"净含量:600ml","confidence":0.96}']),
            StubVisionModelClient("kimi", ['{"text":"净含量：600mL ","confidence":0.98}']),
        ]
    )

    task = await service.submit_consensus_transcription_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-consensus",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.status == "SUCCEEDED"
    assert finished_task.task_kind == TaskKind.CONSENSUS_TRANSCRIPTION
    assert finished_task.consensus_transcription is not None
    assert finished_task.consensus_transcription.summary.agreed_block_count == 1
    assert finished_task.consensus_transcription.summary.review_block_count == 0
    assert finished_task.consensus_transcription.blocks[0].consensus_status == ConsensusStatus.AGREED
    assert finished_task.consensus_transcription.blocks[0].recheck_count == 0
    assert len(finished_task.consensus_transcription.blocks[0].candidates) == 3


async def test_consensus_transcription_task_marks_review_after_single_recheck() -> None:
    kimi_client = StubVisionModelClient(
        "kimi",
        [
            '{"text":"许可证编号：SC10642120250327","confidence":0.98}',
            '{"text":"许可证编号：SC10642120250327","confidence":0.97}',
        ],
    )
    service = build_test_service(
        consensus_vision_clients=[
            StubVisionModelClient(
                "vllm_a",
                ['{"text":"许可证编号：SC10642120250321","confidence":0.97}'],
            ),
            StubVisionModelClient(
                "vllm_b",
                ['{"text":"许可证编号：SC10642120250321","confidence":0.96}'],
            ),
            kimi_client,
        ]
    )

    task = await service.submit_consensus_transcription_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-consensus-review",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)
    artifacts = await service.list_artifacts(task.task_id)

    assert finished_task is not None
    assert finished_task.consensus_transcription is not None
    assert finished_task.consensus_transcription.summary.review_block_count == 1
    assert finished_task.consensus_transcription.blocks[0].consensus_status == ConsensusStatus.REVIEW
    assert finished_task.consensus_transcription.blocks[0].recheck_count == 1
    assert finished_task.consensus_transcription.review_items[0].reason == "candidate_mismatch_after_recheck"
    assert len(kimi_client.requests) == 2
    assert {"segment_plan", "provider_candidates", "consensus_decision"}.issubset(
        {artifact.stage_name for artifact in artifacts}
    )


async def test_consensus_transcription_recheck_uses_latest_candidate_per_provider_for_decision() -> None:
    kimi_client = StubVisionModelClient(
        "kimi",
        [
            '{"text":"许可证编号：SC10642120250327","confidence":0.99}',
            '{"text":"许可证编号：SC10642120250327","confidence":0.98}',
        ],
    )
    service = build_test_service(
        consensus_vision_clients=[
            StubVisionModelClient(
                "vllm_a",
                ['{"text":"许可证编号：SC10642120250321","confidence":0.97}'],
            ),
            StubVisionModelClient(
                "vllm_b",
                ['{"text":"许可证编号：SC10642120250321","confidence":0.96}'],
            ),
            kimi_client,
        ]
    )

    task = await service.submit_consensus_transcription_task(
        filename="sample.png",
        file_bytes=b"fake-image",
        content_type="image/png",
        document_id="doc-consensus-latest-candidate",
        template_id=None,
        debug=True,
    )
    await service.run_task(task.task_id)
    finished_task = await service.get_task(task.task_id)

    assert finished_task is not None
    assert finished_task.consensus_transcription is not None
    assert finished_task.consensus_transcription.blocks[0].final_text == "许可证编号：SC10642120250321"
    assert finished_task.consensus_transcription.review_items[0].provider_disagreements == ["kimi"]

    provider_stage_metrics = service._use_case.telemetry_recorder.provider_stage_metrics
    act_stage_payloads = [
        payload
        for payload in provider_stage_metrics
        if payload["stage_name"] == "act"
    ]
    assert act_stage_payloads
    assert all(payload["block_id"] == "block_1" for payload in act_stage_payloads)
    assert {payload["round_index"] for payload in act_stage_payloads} == {1, 2}
