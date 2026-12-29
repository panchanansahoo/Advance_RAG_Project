"""Local filesystem document storage backend."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional
from uuid import UUID

from backend.storage.base import BaseStorageBackend


class LocalStorageBackend(BaseStorageBackend):
    """Stores uploaded documents on the local filesystem under upload_dir/<doc_id>/."""

    def __init__(self, upload_dir: Path):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        doc_id: UUID,
        filename: str,
        contents: bytes,
        content_type: Optional[str] = None,
    ) -> str:
        doc_dir = self.upload_dir / str(doc_id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        file_path = doc_dir / filename
        with open(file_path, "wb") as f:
            f.write(contents)
        return str(file_path)

    def delete(self, storage_path: str) -> None:
        target = Path(storage_path)
        parent_dir = target.parent
        # Only remove the per-document subdirectory if it lives inside upload_dir
        try:
            parent_dir.resolve().relative_to(self.upload_dir.resolve())
            if parent_dir.exists() and parent_dir.resolve() != self.upload_dir.resolve():
                shutil.rmtree(parent_dir)
                return
        except ValueError:
            pass
        if target.exists():
            target.unlink()

    def exists(self, storage_path: str) -> bool:
        return Path(storage_path).exists()

    @contextmanager
    def get_local_path(self, storage_path: str) -> Iterator[str]:
        yield storage_path
