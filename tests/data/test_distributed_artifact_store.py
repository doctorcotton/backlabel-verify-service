from __future__ import annotations

from io import BytesIO

from backlabel_verify_service.data.distributed import artifact_store as artifact_module
from backlabel_verify_service.data.distributed.artifact_store import (
    OssArtifactContentStore,
)
from backlabel_verify_service.data.runtime_settings import ObjectStoreSettings


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.put_calls: list[dict[str, object]] = []

    def put_object(self, **kwargs):
        self.put_calls.append(kwargs)
        self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))] = bytes(kwargs["Body"])
        return {"ETag": '"etag-1"'}

    def get_object(self, **kwargs):
        return {"Body": BytesIO(self.objects[(str(kwargs["Bucket"]), str(kwargs["Key"]))])}

    def head_bucket(self, **_kwargs):
        return {}

    def close(self) -> None:
        return None


async def test_oss_artifact_store_uses_content_addressed_idempotent_key(monkeypatch) -> None:
    client = _FakeS3Client()
    monkeypatch.setattr(artifact_module.boto3, "client", lambda *_args, **_kwargs: client)
    store = OssArtifactContentStore(
        ObjectStoreSettings(
            backend="oss",
            endpoint_url="https://oss.example.com",
            bucket="backlabel",
            access_key_id="key",
            secret_access_key="secret",
            security_token=None,
            region="auto",
            key_prefix="test",
        )
    )

    first = await store.put_bytes(
        task_id="task-1",
        artifact_id="artifact-1",
        content=b"same-content",
        content_type="application/json",
    )
    second = await store.put_bytes(
        task_id="task-1",
        artifact_id="artifact-1",
        content=b"same-content",
        content_type="application/json",
    )

    assert first.storage_key == second.storage_key
    assert first.storage_uri.startswith("oss://backlabel/test/task-1/artifact-1/")
    assert first.sha256 is not None
    assert first.etag == "etag-1"
    assert await store.get_bytes(first.storage_key) == b"same-content"
