import io

import pytest
from PIL import Image

from backlabel_verify_service.application.models import BlockPlan, PlannedChunk
from backlabel_verify_service.data.artifact_store import InMemoryArtifactContentStore
from backlabel_verify_service.data.block_split_executor import PillowBlockSplitExecutor
from backlabel_verify_service.domain.models import BoundingBox


def _build_png(width: int = 100, height: int = 80) -> bytes:
    image = Image.new("RGB", (width, height), color="white")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


async def test_block_split_executor_converts_normalized_bbox_and_returns_png_chunk() -> None:
    executor = PillowBlockSplitExecutor()
    plan = BlockPlan(
        chunks=[
            PlannedChunk(
                chunk_id="title",
                chunk_type="title_main",
                bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.25),
                reading_order=1,
                rationale="标题区",
            )
        ]
    )

    result = await executor.split(
        image_bytes=_build_png(),
        image_mime_type="image/png",
        block_plan=plan,
        task_id="task_1",
        trace_id="trace_1",
    )

    assert len(result) == 1
    assert result[0].chunk_id == "title"
    assert result[0].bounding_box == BoundingBox(left=10.0, top=16.0, width=30.0, height=20.0)
    assert result[0].width == 30
    assert result[0].height == 20
    assert result[0].image_mime_type == "image/png"


async def test_block_split_executor_rejects_duplicate_chunk_ids() -> None:
    executor = PillowBlockSplitExecutor()
    plan = BlockPlan(
        chunks=[
            PlannedChunk(
                chunk_id="dup",
                chunk_type="title_main",
                bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.25),
                reading_order=1,
                rationale="标题区",
            ),
            PlannedChunk(
                chunk_id="dup",
                chunk_type="title_main",
                bounding_box=BoundingBox(left=0.5, top=0.2, width=0.3, height=0.25),
                reading_order=2,
                rationale="重复区",
            ),
        ]
    )

    with pytest.raises(RuntimeError, match="BLOCK_SPLIT_DUPLICATE_CHUNK_ID"):
        await executor.split(
            image_bytes=_build_png(),
            image_mime_type="image/png",
            block_plan=plan,
            task_id="task_1",
            trace_id="trace_1",
        )


async def test_block_split_executor_persists_chunk_image_to_artifact_store_when_configured() -> None:
    content_store = InMemoryArtifactContentStore()
    executor = PillowBlockSplitExecutor(artifact_content_store=content_store)
    plan = BlockPlan(
        chunks=[
            PlannedChunk(
                chunk_id="title",
                chunk_type="title_main",
                bounding_box=BoundingBox(left=0.1, top=0.2, width=0.3, height=0.25),
                reading_order=1,
                rationale="标题区",
            )
        ]
    )

    result = await executor.split(
        image_bytes=_build_png(),
        image_mime_type="image/png",
        block_plan=plan,
        task_id="task_1",
        trace_id="trace_1",
    )

    assert len(result) == 1
    assert result[0].image_bytes is None
    assert result[0].artifact_id is not None
    assert result[0].storage_pointer is not None
    assert result[0].storage_pointer.storage_key == f"task_1/{result[0].artifact_id}"
    assert await content_store.get_bytes(result[0].storage_pointer.storage_key) is not None
