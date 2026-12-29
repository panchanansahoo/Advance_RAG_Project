"""Abstract base class for document storage backends (local disk or Amazon S3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Optional
from uuid import UUID


class BaseStorageBackend(ABC):
    """Interface for storing, retrieving, and deleting uploaded source documents."""

    @abstractmethod
    def save(
        self,
        doc_id: UUID,
        filename: str,
        contents: bytes,
        content_type: Optional[str] = None,
    ) -> str:
        """Persist document bytes and return its storage path or URI."""

    @abstractmethod
    def delete(self, storage_path: str) -> None:
        """Delete a stored document (and its parent prefix/directory when appropriate)."""

    @abstractmethod
    def exists(self, storage_path: str) -> bool:
        """Return True if the document exists in storage."""

    @abstractmethod
    def get_local_path(self, storage_path: str) -> AbstractContextManager[str]:
        """Yield a local filesystem path for reading the document.

        For remote backends (such as Amazon S3), downloads to a temporary file
        and removes it when the context exits.
        """
