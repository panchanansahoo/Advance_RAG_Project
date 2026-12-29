"""
Pinecone vector store implementation — fully-managed cloud serverless backend.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from backend.retrieval.vector_store.base import BaseVectorStore, VectorSearchResult

logger = logging.getLogger(__name__)


class PineconeVectorStore(BaseVectorStore):
    """
    Vector store backed by Pinecone Serverless.

    Features:
    - Serverless auto-scaling with zero infrastructure overhead.
    - Cloud-hosted persistence (resilient to ephemeral Render/container restarts).
    - Optional namespace isolation for multi-tenant data partitioning.
    """

    def __init__(
        self,
        api_key: str,
        index_name: str = "advanced-rag",
        cloud: str = "aws",
        region: str = "us-east-1",
        namespace: Optional[str] = None,
    ):
        self.api_key = api_key
        self.index_name = index_name.lower().replace("_", "-")
        self.cloud = cloud.lower()
        self.region = region.lower()
        self.namespace = namespace or ""
        self._pc = None
        self._index = None

    def _get_client(self):
        """Lazy-initialize the Pinecone client."""
        if self._pc is None:
            from pinecone import Pinecone

            self._pc = Pinecone(api_key=self.api_key)
            logger.info("Pinecone client initialized")
        return self._pc

    def _ensure_index(self, dimension: int):
        """Ensure the target index exists, creating it as serverless if needed."""
        if self._index is not None:
            return self._index

        pc = self._get_client()
        from pinecone import ServerlessSpec

        if not pc.has_index(self.index_name):
            logger.info(
                "Creating Pinecone serverless index '%s' (dim=%d, cloud=%s, region=%s)...",
                self.index_name,
                dimension,
                self.cloud,
                self.region,
            )
            pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
            # Wait briefly for index readiness
            for _ in range(30):
                desc = pc.describe_index(self.index_name)
                if desc.status.get("ready", False):
                    break
                time.sleep(1)
            logger.info("Pinecone index '%s' is ready", self.index_name)
        else:
            desc = pc.describe_index(self.index_name)
            if desc.dimension != dimension:
                logger.warning(
                    "Pinecone index '%s' dimension mismatch: index=%d, embedding=%d. "
                    "Vectors may fail to upsert if dimensions differ.",
                    self.index_name,
                    desc.dimension,
                    dimension,
                )
            logger.info("Connected to existing Pinecone index '%s'", self.index_name)

        self._index = pc.Index(self.index_name)
        return self._index

    async def initialize(self, collection_name: str, dimension: int) -> None:
        """Initialize connection and verify/create index."""
        # Use explicit index_name if configured, else fall back to collection_name
        if not self.index_name and collection_name:
            self.index_name = collection_name.lower().replace("_", "-")

        await asyncio.to_thread(self._ensure_index, dimension)
        logger.info("PineconeVectorStore initialized for index '%s'", self.index_name)

    @staticmethod
    def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize metadata payload values for Pinecone compliance.
        Pinecone requires metadata fields to be str, int, float, bool, or list of str.
        """
        clean = {}
        for key, val in metadata.items():
            if val is None:
                continue
            if isinstance(val, (str, int, float, bool)):
                clean[key] = val
            elif isinstance(val, list):
                # Ensure all elements in list are strings
                clean[key] = [str(x) for x in val if x is not None]
            else:
                clean[key] = str(val)
        return clean

    async def add(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        payloads: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Batch upsert vectors into Pinecone."""
        if not ids:
            return

        index = self._index or await asyncio.to_thread(self._ensure_index, len(embeddings[0]))

        vectors = []
        for i, (id_, emb) in enumerate(zip(ids, embeddings)):
            meta = self._sanitize_metadata(payloads[i]) if payloads and i < len(payloads) else {}
            vectors.append({"id": str(id_), "values": emb, "metadata": meta})

        # Upsert in batches of 100 to stay well within network payload limits
        batch_size = 100
        for start in range(0, len(vectors), batch_size):
            batch = vectors[start : start + batch_size]
            await asyncio.to_thread(
                index.upsert,
                vectors=batch,
                namespace=self.namespace,
            )

        logger.info(
            "Upserted %d vectors to Pinecone index '%s' (namespace='%s')",
            len(vectors),
            self.index_name,
            self.namespace,
        )

    @staticmethod
    def _build_filter(filters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Convert standard filter dict into Pinecone filter operators."""
        if not filters:
            return None

        pinecone_filter = {}
        for key, val in filters.items():
            if val is None:
                continue
            if isinstance(val, list):
                str_vals = [str(x) for x in val if x is not None]
                if len(str_vals) == 1:
                    pinecone_filter[key] = {"$eq": str_vals[0]}
                elif len(str_vals) > 1:
                    pinecone_filter[key] = {"$in": str_vals}
            elif isinstance(val, (int, float, bool)):
                pinecone_filter[key] = {"$eq": val}
            else:
                pinecone_filter[key] = {"$eq": str(val)}

        return pinecone_filter if pinecone_filter else None

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorSearchResult]:
        """Perform cosine similarity search on Pinecone index."""
        index = self._index or await asyncio.to_thread(self._ensure_index, len(query_embedding))

        pinecone_filter = self._build_filter(filters)

        query_kwargs = {
            "vector": query_embedding,
            "top_k": top_k,
            "include_metadata": True,
            "namespace": self.namespace,
        }
        if pinecone_filter:
            query_kwargs["filter"] = pinecone_filter

        try:
            res = await asyncio.to_thread(index.query, **query_kwargs)
        except Exception as e:
            if "dimension" in str(e).lower():
                logger.warning("Pinecone search dimension mismatch: %s. Returning empty results.", e)
                return []
            raise

        search_results: List[VectorSearchResult] = []
        matches = getattr(res, "matches", []) or []

        for match in matches:
            score = float(match.score) if match.score is not None else 0.0
            payload = dict(match.metadata) if match.metadata else {}
            search_results.append(
                VectorSearchResult(
                    id=str(match.id),
                    score=score,
                    payload=payload,
                )
            )

        return search_results

    async def delete(self, ids: List[str]) -> None:
        """Delete vectors by their IDs."""
        if not ids:
            return

        index = self._index
        if index is None:
            return

        await asyncio.to_thread(
            index.delete,
            ids=[str(i) for i in ids],
            namespace=self.namespace,
        )
        logger.info("Deleted %d vectors from Pinecone index '%s'", len(ids), self.index_name)

    async def delete_by_filter(self, filters: Dict[str, Any]) -> None:
        """Delete vectors matching metadata filters."""
        if not filters or self._index is None:
            return

        pinecone_filter = self._build_filter(filters)
        if not pinecone_filter:
            return

        await asyncio.to_thread(
            self._index.delete,
            filter=pinecone_filter,
            namespace=self.namespace,
        )
        logger.info("Deleted vectors by filter from Pinecone index '%s'", self.index_name)

    async def count(self) -> int:
        """Return total vector count in index (or specific namespace)."""
        if self._index is None:
            return 0

        stats = await asyncio.to_thread(self._index.describe_index_stats)
        if self.namespace and hasattr(stats, "namespaces") and stats.namespaces:
            ns_stats = stats.namespaces.get(self.namespace)
            if ns_stats and hasattr(ns_stats, "vector_count"):
                return ns_stats.vector_count
        return getattr(stats, "total_vector_count", 0) or 0
