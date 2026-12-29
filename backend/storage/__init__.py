"""Document storage backend factory (local disk or Amazon S3)."""

from __future__ import annotations

from typing import Optional

from backend.config import get_settings
from backend.storage.base import BaseStorageBackend
from backend.storage.local import LocalStorageBackend
from backend.storage.s3 import S3StorageBackend, is_s3_uri, parse_s3_uri

_storage_instance: Optional[BaseStorageBackend] = None


def get_storage_backend() -> BaseStorageBackend:
    """Return the configured storage backend singleton."""
    global _storage_instance
    if _storage_instance is None:
        settings = get_settings()
        provider = getattr(settings, "storage_provider", "local").lower()
        if provider == "s3":
            _storage_instance = S3StorageBackend(
                bucket=settings.s3_bucket or "",
                region=settings.s3_region,
                prefix=settings.s3_prefix,
            )
        else:
            _storage_instance = LocalStorageBackend(upload_dir=settings.upload_path)
    return _storage_instance


def reset_storage_backend() -> None:
    """Reset the cached storage backend singleton (useful for tests)."""
    global _storage_instance
    _storage_instance = None


__all__ = [
    "BaseStorageBackend",
    "LocalStorageBackend",
    "S3StorageBackend",
    "get_storage_backend",
    "reset_storage_backend",
    "is_s3_uri",
    "parse_s3_uri",
]
