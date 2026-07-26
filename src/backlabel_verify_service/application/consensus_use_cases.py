from __future__ import annotations

import asyncio
import io
import json
from dataclasses import dataclass
from time import perf_counter

from backlabel_verify_service.application.models import DocumentConsensusBlock, PreparedSourceDocument, VisionModelRequest
from backlabel_verify_service.application.provider_fanout_service import ProviderFanoutService
from backlabel_verify_service.application.pipeline_registry import PipelineContext, StageArtifact, StageMetric
from backlabel_verify_service.application.ports import ConsensusBlockSegmenter, OcrProvider, SourceDocumentPreprocessError, SourceDocumentPreprocessor, VisionModelClient
from backlabel_verify_service.data.consensus_judge import ConsensusDecision, ConsensusJudge
from backlabel_verify_service.domain.models import (
    BoundingBox,
    ConsensusBlock,
    ConsensusCandidate,
    ConsensusReviewItem,
    ConsensusStatus,
    ConsensusTranscriptionResult,
    ConsensusTranscriptionSummary,
    PipelineProfile,
    RecognizedTextLine,
    WorkflowStage,
)


@dataclass(slots=True)
class ConsensusExecutionResult:
    consensus_transcription_result: ConsensusTranscriptionResult
    stage_artifacts: list[StageArtifact]
    stage_metrics: list[StageMetric]
    provider_events: list[dict[str, object]]


def _stage_metric(stage_name: str, provider_name: str, started_at: float) -> StageMetric:
    return StageMetric(
        stage_name=stage_name,
        provider_name=provider_name,
        status="succeeded",
        duration_ms=(perf_counter() - started_at) * 1000,
    )


class ConsensusTranscribeDocumentUseCase:
    # 共识转写只负责切块、多路候选和分歧复核，不承担字段核对。
    def __init__(
        self,
        *,
        source_document_preprocessor: SourceDocumentPreprocessor,
        ocr_provider: OcrProvider,
        block_segmenter: ConsensusBlockSegmenter,
        vision_clients: list[VisionModelClient],
        consensus_judge: ConsensusJudge | None = None,
        provider_fanout_service: ProviderFanoutService | None = None,
    ) -> None:
        self._source_document_preprocessor = source_document_preprocessor
        self._ocr_provider = ocr_provider
        self._block_segmenter = block_segmenter
        self._vision_clients = list(vision_clients)
        self._consensus_judge = consensus_judge or ConsensusJudge()
        self._provider_fanout_service = provider_fanout_service or ProviderFanoutService()

    async def execute(
        self,
        *,
        filename: str,
        content_type: str | None,
        source_file_bytes: bytes,
        document_id: str | None,
        template_id: str | None,
        debug: bool,
    ) -> ConsensusExecutionResult:
        stage_artifacts: list[StageArtifact] = []
        stage_metrics: list[StageMetric] = []
        provider_events: list[dict[str, object]] = []

        self._ensure_supported_upload(filename=filename, content_type=content_type)
        normalize_started_at = perf_counter()
        try:
            prepared_source = await self._source_document_preprocessor.preprocess(
                filename=filename,
                content_type=content_type,
                file_bytes=source_file_bytes,
            )
        except SourceDocumentPreprocessError:
            raise
        except Exception as error:
            raise SourceDocumentPreprocessError(str(error)) from error
        self._ensure_supported_image(prepared_source)
        stage_artifacts.append(
            StageArtifact(
                stage_name=WorkflowStage.NORMALIZE.value,
                provider_name=prepared_source.preprocessor_name or "source-document-preprocessor",
                content_type=prepared_source.content_type,
                content=prepared_source.file_bytes,
                always_include=debug,
                summary={
                    "sourceFilename": filename,
                    "targetFilename": prepared_source.filename,
                    "preprocessed": prepared_source.preprocessed,
                },
            )
        )
        stage_metrics.append(
            _stage_metric(
                WorkflowStage.NORMALIZE.value,
                prepared_source.preprocessor_name or "source-document-preprocessor",
                normalize_started_at,
            )
        )

        segment_started_at = perf_counter()
        ocr_context = PipelineContext(
            task_id="consensus-segment",
            trace_id="consensus-segment",
            filename=prepared_source.filename,
            file_bytes=prepared_source.file_bytes,
            document_id=document_id or "consensus-transcription",
            template_id=template_id,
            debug=debug,
            pipeline_profile=PipelineProfile.OCR_ONLY,
            expected_fields=[],
            source_filename=filename,
            source_file_bytes=source_file_bytes,
            source_content_type=content_type,
            parsed_document=None,
        )
        ocr_result = await self._ocr_provider.recognize(ocr_context)
        blocks = await self._block_segmenter.segment(recognized_lines=ocr_result.lines)
        stage_artifacts.append(
            StageArtifact(
                stage_name="segment_plan",
                provider_name="heuristic-label-block-segmenter",
                content_type="application/json",
                content=json.dumps(
                    {
                        "blocks": [
                            {
                                "blockId": block.block_id,
                                "blockType": block.block_type,
                                "seedText": block.seed_text,
                                "bbox": self._serialize_bbox(block.bounding_box),
                            }
                            for block in blocks
                        ]
                    },
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={"totalBlockCount": len(blocks)},
            )
        )
        stage_metrics.append(_stage_metric("segment", "heuristic-label-block-segmenter", segment_started_at))

        all_candidates: list[ConsensusCandidate] = []
        final_blocks: list[ConsensusBlock] = []
        review_items: list[ConsensusReviewItem] = []

        for block in blocks:
            block_candidates, block_metrics = await self._run_block_round(
                block=block,
                round_index=1,
                providers=self._vision_clients,
                prepared_source=prepared_source,
            )
            all_candidates.extend(block_candidates)
            stage_metrics.extend(block_metrics)
            decision = self._consensus_judge.decide(block_id=block.block_id, candidates=block_candidates)
            recheck_count = 0
            final_candidates = list(block_candidates)
            focus_bbox = block.bounding_box
            if decision.status == ConsensusStatus.REVIEW and decision.disagreeing_providers:
                recheck_count = 1
                focus_bbox = self._tighten_bbox(block)
                rerun_providers = [
                    provider for provider in self._vision_clients if provider.provider_name in set(decision.disagreeing_providers)
                ]
                rerun_candidates, rerun_metrics = await self._run_block_round(
                    block=self._replace_block_bbox(block, focus_bbox),
                    round_index=2,
                    providers=rerun_providers,
                    prepared_source=prepared_source,
                )
                stage_metrics.extend(rerun_metrics)
                final_candidates.extend(rerun_candidates)
                all_candidates.extend(rerun_candidates)
                decision = self._consensus_judge.decide(block_id=block.block_id, candidates=final_candidates)

            final_blocks.append(
                ConsensusBlock(
                    block_id=block.block_id,
                    block_type=block.block_type,
                    bounding_box=block.bounding_box,
                    final_text=decision.final_text,
                    consensus_status=decision.status,
                    candidates=final_candidates,
                    recheck_count=recheck_count,
                )
            )
            if decision.status == ConsensusStatus.REVIEW:
                review_items.append(
                    ConsensusReviewItem(
                        block_id=block.block_id,
                        reason="candidate_mismatch_after_recheck" if recheck_count else decision.reason,
                        focus_bounding_box=focus_bbox,
                        provider_disagreements=decision.disagreeing_providers,
                    )
                )

        summary = ConsensusTranscriptionSummary(
            total_block_count=len(final_blocks),
            agreed_block_count=sum(1 for block in final_blocks if block.consensus_status == ConsensusStatus.AGREED),
            review_block_count=sum(1 for block in final_blocks if block.consensus_status == ConsensusStatus.REVIEW),
            provider_names=[provider.provider_name for provider in self._vision_clients],
        )
        ordered_blocks = sorted(final_blocks, key=lambda block: (block.bounding_box.top, block.bounding_box.left))
        result = ConsensusTranscriptionResult(
            summary=summary,
            full_text="\n".join(block.final_text for block in ordered_blocks if block.final_text.strip()),
            blocks=ordered_blocks,
            review_items=review_items,
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name="provider_candidates",
                provider_name="consensus-react",
                content_type="application/json",
                content=json.dumps(
                    {"blocks": [self._serialize_block_candidates(block) for block in final_blocks]},
                    ensure_ascii=False,
                ),
                always_include=True,
                summary={"candidateCount": len(all_candidates)},
            )
        )
        stage_artifacts.append(
            StageArtifact(
                stage_name="consensus_decision",
                provider_name="consensus-react",
                content_type="application/json",
                content=json.dumps(self._serialize_consensus_result(result), ensure_ascii=False),
                always_include=True,
                summary={
                    "agreedBlockCount": summary.agreed_block_count,
                    "reviewBlockCount": summary.review_block_count,
                },
            )
        )
        return ConsensusExecutionResult(
            consensus_transcription_result=result,
            stage_artifacts=stage_artifacts,
            stage_metrics=stage_metrics,
            provider_events=provider_events,
        )

    def _ensure_supported_upload(self, *, filename: str, content_type: str | None) -> None:
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        if normalized_content_type in {"image/png", "image/jpeg", "image/jpg"}:
            return
        lower_filename = filename.lower()
        if lower_filename.endswith(".png") or lower_filename.endswith(".jpg") or lower_filename.endswith(".jpeg"):
            return
        raise RuntimeError("共识转写当前仅支持 PNG/JPG 单页图片")

    def _ensure_supported_image(self, prepared_source: PreparedSourceDocument) -> None:
        if prepared_source.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
            raise RuntimeError("共识转写当前仅支持 PNG/JPG 单页图片")

    async def _run_block_round(
        self,
        *,
        block: DocumentConsensusBlock,
        round_index: int,
        providers: list[VisionModelClient],
        prepared_source: PreparedSourceDocument,
    ) -> tuple[list[ConsensusCandidate], list[StageMetric]]:
        image_bytes = self._crop_block_image(
            file_bytes=prepared_source.file_bytes,
            bounding_box=block.bounding_box,
            padding_ratio=0.12 if round_index == 1 else 0.05,
        )
        request = VisionModelRequest(
            system_prompt="你是包装背标 OCR 助手，请只转写该块里可见的文字，保留换行、数字和单位，不补全外部知识。",
            user_prompt=f"请输出当前文本块的最终文字。块类型：{block.block_type}。OCR 草稿：{block.seed_text or '(空)'}",
            image_bytes=image_bytes,
            image_mime_type="image/png",
            json_schema_name="consensus_block_transcription",
            json_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["text", "confidence"],
                "additionalProperties": False,
            },
        )
        responses, metrics = await self._provider_fanout_service.execute(
            providers=providers,
            request=request,
            stage_name="act",
            block_id=block.block_id,
            round_index=round_index,
            execution_mode="all",
        )
        candidates = [
            self._build_candidate_from_response(
                provider_name=response.provider_name,
                block=block,
                round_index=round_index,
                output_text=response.output_text,
                error_message=response.error_message,
            )
            for response in responses
        ]
        return candidates, metrics

    def _build_candidate_from_response(
        self,
        *,
        provider_name: str,
        block: DocumentConsensusBlock,
        round_index: int,
        output_text: str | None,
        error_message: str | None,
    ) -> ConsensusCandidate:
        if error_message is not None:
            return ConsensusCandidate(
                provider_name=provider_name,
                round_index=round_index,
                text="",
                confidence=0.0,
                normalized_text="",
                bounding_box=block.bounding_box,
            )
        payload = json.loads(output_text or "{}")
        candidate = ConsensusCandidate(
            provider_name=provider_name,
            round_index=round_index,
            text=str(payload["text"]),
            confidence=float(payload["confidence"]),
            normalized_text=self._consensus_judge.normalize_text(str(payload["text"])),
            bounding_box=block.bounding_box,
        )
        return candidate

    def _crop_block_image(
        self,
        *,
        file_bytes: bytes,
        bounding_box: BoundingBox,
        padding_ratio: float,
    ) -> bytes:
        try:
            from PIL import Image
        except ImportError:
            return file_bytes
        try:
            image = Image.open(io.BytesIO(file_bytes))
        except Exception:
            return file_bytes
        padding_x = max(4, int(bounding_box.width * padding_ratio))
        padding_y = max(4, int(bounding_box.height * padding_ratio))
        left = max(0, int(bounding_box.left - padding_x))
        top = max(0, int(bounding_box.top - padding_y))
        right = min(image.width, int(bounding_box.left + bounding_box.width + padding_x))
        bottom = min(image.height, int(bounding_box.top + bounding_box.height + padding_y))
        if right <= left or bottom <= top:
            return file_bytes
        cropped = image.crop((left, top, right, bottom))
        output = io.BytesIO()
        cropped.save(output, format="PNG")
        return output.getvalue()

    def _tighten_bbox(self, block: DocumentConsensusBlock) -> BoundingBox:
        if not block.recognized_lines:
            return block.bounding_box
        return self._merge_bounding_boxes([line.bounding_box for line in block.recognized_lines])

    def _merge_bounding_boxes(self, boxes: list[BoundingBox]) -> BoundingBox:
        left = min(box.left for box in boxes)
        top = min(box.top for box in boxes)
        right = max(box.left + box.width for box in boxes)
        bottom = max(box.top + box.height for box in boxes)
        return BoundingBox(left=left, top=top, width=right - left, height=bottom - top)

    def _replace_block_bbox(self, block: DocumentConsensusBlock, bbox: BoundingBox) -> DocumentConsensusBlock:
        return DocumentConsensusBlock(
            block_id=block.block_id,
            block_type=block.block_type,
            bounding_box=bbox,
            seed_text=block.seed_text,
            recognized_lines=block.recognized_lines,
        )

    def _serialize_bbox(self, bbox: BoundingBox) -> dict[str, float]:
        return {
            "left": bbox.left,
            "top": bbox.top,
            "width": bbox.width,
            "height": bbox.height,
        }

    def _serialize_block_candidates(self, block: ConsensusBlock) -> dict[str, object]:
        return {
            "blockId": block.block_id,
            "blockType": block.block_type,
            "consensusStatus": block.consensus_status.value,
            "recheckCount": block.recheck_count,
            "candidates": [
                {
                    "providerName": candidate.provider_name,
                    "round": candidate.round_index,
                    "text": candidate.text,
                    "confidence": candidate.confidence,
                    "normalizedText": candidate.normalized_text,
                }
                for candidate in block.candidates
            ],
        }

    def _serialize_consensus_result(self, result: ConsensusTranscriptionResult) -> dict[str, object]:
        return {
            "summary": {
                "totalBlockCount": result.summary.total_block_count,
                "agreedBlockCount": result.summary.agreed_block_count,
                "reviewBlockCount": result.summary.review_block_count,
                "providerNames": result.summary.provider_names,
            },
            "reviewItems": [
                {
                    "blockId": item.block_id,
                    "reason": item.reason,
                    "providerDisagreements": item.provider_disagreements,
                }
                for item in result.review_items
            ],
        }
