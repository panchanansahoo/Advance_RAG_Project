"""Amazon S3 document storage backend."""

from __future__ import annotations

import logging
import mimetypes
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Tuple
from urllib.parse import urlparse
from uuid import UUID

from backend.storage.base import BaseStorageBackend

logger = logging.getLogger(__name__)


def is_s3_uri(path: str) -> bool:
    """Return True if path is an s3:// URI."""
    return isinstance(path, str) and path.startswith("s3://")


def parse_s3_uri(uri: str) -> Tuple[str, str]:
    """Parse s3://bucket/key into (bucket, key)."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


class S3StorageBackend(BaseStorageBackend):
    """Stores uploaded source documents in an Amazon S3 bucket."""

    def __init__(
        self,
        bucket: str,
        region: str = "us-east-1",
        prefix: str = "documents/",
        s3_client=None,
    ):
        if not bucket:
            raise ValueError("S3_BUCKET must be set when STORAGE_PROVIDER=s3")
        self.bucket = bucket
        self.region = region
        self.prefix = prefix.strip("/")
        self._client = s3_client

    @property
    def client(self):
        if self._client is None:
            import boto3

            self._client = boto3.client("s3", region_name=self.region)
        return self._client

    def _build_key(self, doc_id: UUID, filename: str) -> str:
        safe_name = Path(filename).name
        if self.prefix:
            return f"{self.prefix}/{doc_id}/{safe_name}"
        return f"{doc_id}/{safe_name}"

    def save(
        self,
        doc_id: UUID,
        filename: str,
        contents: bytes,
        content_type: Optional[str] = None,
    ) -> str:
        key = self._build_key(doc_id, filename)
        resolved_type = content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=contents,
            ContentType=resolved_type,
        )
        uri = f"s3://{self.bucket}/{key}"
        logger.info("Uploaded document to S3: %s (%d bytes)", uri, len(contents))
        return uri

    def delete(self, storage_path: str) -> None:
        if not is_s3_uri(storage_path):
            # Fall back safely if a legacy local path is deleted after migrating to S3
            p = Path(storage_path)
            if p.exists():
                p.unlink()
            return
        bucket, key = parse_s3_uri(storage_path)
        self.client.delete_object(Bucket=bucket, Key=key)
        logger.info("Deleted document from S3: %s", storage_path)

    def exists(self, storage_path: str) -> bool:
        if not is_s3_uri(storage_path):
            return Path(storage_path).exists()
        bucket, key = parse_s3_uri(storage_path)
        try:
            self.client.head_object(Bucket=bucket, Key=key)
            return True
        except Exception:
            return False

    @contextmanager
    def get_local_path(self, storage_path: str) -> Iterator[str]:
        if not is_s3_uri(storage_path):
            yield storage_path
            return

        bucket, key = parse_s3_uri(storage_path)
        suffix = Path(key).suffix
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix="rag_s3_")
        os.close(tmp_fd)
        try:
            self.client.download_file(bucket, key, tmp_path)
            yield tmp_path
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError as exc:
                    logger.debug("Failed to remove temp S3 file %s: %s", tmp_path, exc)
