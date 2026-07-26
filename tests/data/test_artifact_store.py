from backlabel_verify_service.data.artifact_store import (
    InMemoryArtifactContentStore,
    InMemoryArtifactIndexRepository,
)
from backlabel_verify_service.domain.models import ArtifactReference


async def test_in_memory_artifact_index_and_content_store_are_independent() -> None:
    index_repository = InMemoryArtifactIndexRepository()
    content_store = InMemoryArtifactContentStore()

    pointer = await content_store.put_bytes(
        task_id="task-1",
        artifact_id="artifact-1",
        content=b'{"result":"ok"}',
        content_type="application/json",
    )
    artifact = ArtifactReference(
        artifact_id="artifact-1",
        stage_name="verification_report",
        provider_name="verification-kernel",
        content_type="application/json",
        storage_uri=pointer.storage_uri,
        summary={"contentLength": pointer.content_length},
    )

    await index_repository.save_reference("task-1", artifact)

    assert pointer.storage_key == "task-1/artifact-1"
    assert await content_store.get_bytes(pointer.storage_key) == b'{"result":"ok"}'
    assert await index_repository.get_by_id("artifact-1") == artifact
    assert await index_repository.list_by_task("task-1") == [artifact]
