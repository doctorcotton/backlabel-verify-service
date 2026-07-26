from __future__ import annotations

import io
import math
from uuid import uuid4

from PIL import Image

from backlabel_verify_service.application.models import (
    BlockPlan,
    BoundingBox,
    SplitChunkArtifact,
)
from backlabel_verify_service.application.ports import ArtifactContentStore
from backlabel_verify_service.observability.langsmith_tracing import (
    bind_run_metadata,
    traceable_stage,
)


class PillowBlockSplitExecutor:
    provider_name = "pillow-block-split-executor"
    _MIN_AREA_RATIO = 0.0001

    def __init__(self, artifact_content_store: ArtifactContentStore | None = None) -> None:
        self._artifact_content_store = artifact_content_store

    @traceable_stage("block_split_plan", run_type="tool")
    async def split(
        self,
        *,
        image_bytes: bytes,
        image_mime_type: str,
        block_plan: BlockPlan,
        task_id: str,
        trace_id: str,
    ) -> list[SplitChunkArtifact]:
        bind_run_metadata(trace_id=trace_id, task_id=task_id, chunk_count=len(block_plan.chunks))
        del image_mime_type
        image = Image.open(io.BytesIO(image_bytes))
        self._validate_plan(block_plan)
        results: list[SplitChunkArtifact] = []
        for chunk in block_plan.chunks:
            pixel_bbox = self._resolve_bbox(chunk.bounding_box, image.width, image.height)
            left = max(0, math.floor(pixel_bbox.left))
            top = max(0, math.floor(pixel_bbox.top))
            right = min(image.width, math.ceil(pixel_bbox.left + pixel_bbox.width))
            bottom = min(image.height, math.ceil(pixel_bbox.top + pixel_bbox.height))
            if right <= left or bottom <= top:
                raise RuntimeError(f"BLOCK_SPLIT_INVALID_BBOX:{chunk.chunk_id}")
            if ((right - left) * (bottom - top)) / float(image.width * image.height) < self._MIN_AREA_RATIO:
                raise RuntimeError(f"BLOCK_SPLIT_TOO_SMALL:{chunk.chunk_id}")
            cropped = image.crop((left, top, right, bottom))
            output = io.BytesIO()
            cropped.save(output, format="PNG")
            chunk_bytes = output.getvalue()
            artifact_id: str | None = None
            storage_pointer = None
            if self._artifact_content_store is not None:
                artifact_id = f"artifact_split_chunk_{chunk.chunk_id}_{uuid4().hex}"
                storage_pointer = await self._artifact_content_store.put_bytes(
                    task_id=task_id,
                    artifact_id=artifact_id,
                    content=chunk_bytes,
                    content_type="image/png",
                )
            results.append(
                SplitChunkArtifact(
                    chunk_id=chunk.chunk_id,
                    chunk_type=chunk.chunk_type,
                    image_bytes=None if storage_pointer is not None else chunk_bytes,
                    image_mime_type="image/png",
                    width=right - left,
                    height=bottom - top,
                    bounding_box=BoundingBox(
                        left=float(left),
                        top=float(top),
                        width=float(right - left),
                        height=float(bottom - top),
                    ),
                    reading_order=chunk.reading_order,
                    duplicate_group=chunk.duplicate_group,
                    ignore=chunk.ignore,
                    rationale=chunk.rationale,
                    artifact_id=artifact_id,
                    storage_pointer=storage_pointer,
                )
            )
        return results

    def _validate_plan(self, block_plan: BlockPlan) -> None:
        if not block_plan.chunks:
            raise RuntimeError("BLOCK_SPLIT_EMPTY_PLAN")
        seen_chunk_ids: set[str] = set()
        seen_reading_orders: set[int] = set()
        for chunk in block_plan.chunks:
            if chunk.chunk_id in seen_chunk_ids:
                raise RuntimeError(f"BLOCK_SPLIT_DUPLICATE_CHUNK_ID:{chunk.chunk_id}")
            seen_chunk_ids.add(chunk.chunk_id)
            if chunk.reading_order <= 0:
                raise RuntimeError(f"BLOCK_SPLIT_INVALID_READING_ORDER:{chunk.chunk_id}")
            if chunk.reading_order in seen_reading_orders:
                raise RuntimeError(f"BLOCK_SPLIT_DUPLICATE_READING_ORDER:{chunk.chunk_id}")
            seen_reading_orders.add(chunk.reading_order)
            self._validate_normalized_bbox(chunk.bounding_box, chunk.chunk_id)

    def _validate_normalized_bbox(self, bbox: BoundingBox, chunk_id: str) -> None:
        values = (bbox.left, bbox.top, bbox.width, bbox.height)
        if not all(0.0 <= value <= 1.0 for value in values):
            raise RuntimeError(f"BLOCK_SPLIT_OUT_OF_RANGE:{chunk_id}")
        if bbox.width <= 0 or bbox.height <= 0:
            raise RuntimeError(f"BLOCK_SPLIT_ZERO_SIZE:{chunk_id}")
        if bbox.left + bbox.width > 1.0 or bbox.top + bbox.height > 1.0:
            raise RuntimeError(f"BLOCK_SPLIT_OVERFLOW:{chunk_id}")

    def _resolve_bbox(self, bbox: BoundingBox, image_width: int, image_height: int) -> BoundingBox:
        return BoundingBox(
            left=bbox.left * image_width,
            top=bbox.top * image_height,
            width=bbox.width * image_width,
            height=bbox.height * image_height,
        )
