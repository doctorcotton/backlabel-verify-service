from __future__ import annotations

import asyncio
import hashlib
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backlabel_verify_service.data.distributed.database import ArtifactRow
from backlabel_verify_service.data.runtime_settings import ObjectStoreSettings
from backlabel_verify_service.domain.models import (
    ArtifactReference,
    ArtifactStoragePointer,
)


class PostgresArtifactIndexRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def save_reference(self, task_id: str, artifact: ArtifactReference) -> None:
        statement = insert(ArtifactRow).values(
            artifact_id=artifact.artifact_id,
            task_id=task_id,
            stage_name=artifact.stage_name,
            provider_name=artifact.provider_name,
            content_type=artifact.content_type,
            storage_uri=artifact.storage_uri,
            sha256=artifact.sha256,
            etag=artifact.etag,
            content_length=artifact.content_length,
            summary=artifact.summary,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[ArtifactRow.artifact_id],
            set_={
                "storage_uri": statement.excluded.storage_uri,
                "sha256": statement.excluded.sha256,
                "etag": statement.excluded.etag,
                "content_length": statement.excluded.content_length,
                "summary": statement.excluded.summary,
            },
        )
        async with self._session_factory.begin() as session:
            await session.execute(statement)

    async def list_by_task(self, task_id: str) -> list[ArtifactReference]:
        async with self._session_factory() as session:
            result = await session.execute(
                select(ArtifactRow)
                .where(ArtifactRow.task_id == task_id)
                .order_by(ArtifactRow.created_at, ArtifactRow.artifact_id)
            )
            return [_to_reference(row) for row in result.scalars()]

    async def get_by_id(self, artifact_id: str) -> ArtifactReference | None:
        async with self._session_factory() as session:
            row = await session.get(ArtifactRow, artifact_id)
            return _to_reference(row) if row is not None else None


class OssArtifactContentStore:
    """通过 S3 兼容协议访问集团 OSS；MinIO 仅用于本地集成测试。"""

    def __init__(self, settings: ObjectStoreSettings) -> None:
        self._settings = settings
        self._scheme = "oss" if settings.backend == "oss" else "s3"
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.endpoint_url,
            aws_access_key_id=settings.access_key_id,
            aws_secret_access_key=settings.secret_access_key,
            aws_session_token=settings.security_token,
            region_name=None if settings.region == "auto" else settings.region,
            config=Config(s3={"addressing_style": settings.addressing_style}),
        )

    async def put_bytes(
        self,
        *,
        task_id: str,
        artifact_id: str,
        content: bytes,
        content_type: str,
    ) -> ArtifactStoragePointer:
        digest = hashlib.sha256(content).hexdigest()
        storage_key = "/".join(
            part.strip("/")
            for part in (self._settings.key_prefix, task_id, artifact_id, digest)
            if part.strip("/")
        )

        def _put() -> str | None:
            response = self._client.put_object(
                Bucket=self._settings.bucket,
                Key=storage_key,
                Body=content,
                ContentType=content_type,
                Metadata={"sha256": digest},
            )
            etag = response.get("ETag")
            return etag.strip('"') if isinstance(etag, str) else None

        etag = await asyncio.to_thread(_put)
        return ArtifactStoragePointer(
            storage_key=storage_key,
            storage_uri=f"{self._scheme}://{self._settings.bucket}/{storage_key}",
            content_length=len(content),
            sha256=digest,
            etag=etag,
        )

    async def get_bytes(self, storage_key: str) -> bytes | None:
        def _get() -> bytes | None:
            try:
                response = self._client.get_object(Bucket=self._settings.bucket, Key=storage_key)
            except ClientError as error:
                code = str(error.response.get("Error", {}).get("Code", ""))
                if code in {"NoSuchKey", "404", "NotFound"}:
                    return None
                raise
            return response["Body"].read()

        return await asyncio.to_thread(_get)

    async def get_bytes_by_uri(self, storage_uri: str) -> bytes | None:
        parsed = urlparse(storage_uri)
        if parsed.scheme not in {"oss", "s3"} or parsed.netloc != self._settings.bucket:
            return None
        return await self.get_bytes(parsed.path.lstrip("/"))

    async def ping(self) -> None:
        await asyncio.to_thread(self._client.head_bucket, Bucket=self._settings.bucket)

    async def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await asyncio.to_thread(close)


def _to_reference(row: ArtifactRow) -> ArtifactReference:
    return ArtifactReference(
        artifact_id=row.artifact_id,
        stage_name=row.stage_name,
        provider_name=row.provider_name,
        content_type=row.content_type,
        storage_uri=row.storage_uri,
        summary=dict(row.summary or {}),
        sha256=row.sha256,
        etag=row.etag,
        content_length=row.content_length,
    )
