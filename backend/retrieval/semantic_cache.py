"""
Semantic Cache — Similarity-based response caching for rapid RAG response.

Matches incoming user queries against cached query embeddings using cosine similarity.
If similarity >= threshold (default 0.92), returns the cached answer + citations instantly,
bypassing vector search, BM25, rerankers, and LLM generation.
"""

from __future__ import annotations

import logging
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from backend.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class CachedEntry:
    """A single cached query, its embedding, and the generated response."""
    query: str
    embedding: np.ndarray  # 1D numpy array, float32
    norm: float            # Precomputed L2 norm
    response: Dict[str, Any]
    document_ids: Optional[tuple] = None  # Sorted tuple of document IDs for scope matching
    owner_key: Optional[str] = None
    route: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    hits: int = 0


class SemanticCache:
    """
    Thread-safe in-memory semantic cache with vectorized cosine similarity matching
    and scope-aware isolation (document IDs & user ownership).
    """

    def __init__(
        self,
        similarity_threshold: Optional[float] = None,
        ttl_seconds: Optional[int] = None,
        max_entries: Optional[int] = None,
    ):
        settings = get_settings()
        self.threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else getattr(settings, "semantic_cache_threshold", 0.92)
        )
        self.ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else getattr(settings, "semantic_cache_ttl_seconds", 86400)
        )
        self.max_entries = (
            max_entries
            if max_entries is not None
            else getattr(settings, "semantic_cache_max_entries", 2000)
        )
        self._entries: List[CachedEntry] = []
        self._lock = threading.Lock()
        self._total_lookups = 0
        self._total_hits = 0

    @staticmethod
    def _normalize_doc_ids(document_ids: Optional[List[str]]) -> Optional[tuple]:
        """Convert list of document IDs into a consistent sorted tuple."""
        if not document_ids:
            return None
        return tuple(sorted(str(d) for d in document_ids if d))

    def get(
        self,
        query_embedding: List[float],
        document_ids: Optional[List[str]] = None,
        owner_key: Optional[str] = None,
        route: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Check if a semantically similar query exists in cache.

        Args:
            query_embedding: Vector representation of the user query.
            document_ids: Optional list of document filter IDs.
            owner_key: The authenticated user's ownership key for multi-tenant isolation.
            route: Optional forced execution route.

        Returns:
            Cached response dictionary if similarity >= threshold, else None.
        """
        if not query_embedding:
            return None

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return None

        target_doc_scope = self._normalize_doc_ids(document_ids)
        now = time.time()

        with self._lock:
            self._total_lookups += 1

            if not self._entries:
                return None

            # Filter candidates by scope, TTL, and owner_key
            candidates: List[CachedEntry] = []
            for entry in self._entries:
                # Check TTL
                if now - entry.timestamp > self.ttl:
                    continue

                # Multi-tenancy: isolate private user caches
                if entry.owner_key != owner_key:
                    continue

                # Document scope must match
                if entry.document_ids != target_doc_scope:
                    continue

                # If a specific route is requested, match route
                if route and entry.route and route.lower() != entry.route.lower():
                    continue

                candidates.append(entry)

            if not candidates:
                return None

            # Vectorized cosine similarity computation across valid candidates
            matrix = np.vstack([c.embedding for c in candidates])
            norms = np.array([c.norm for c in candidates], dtype=np.float32)

            # Dot products: (N, D) @ (D,) -> (N,)
            dot_products = np.dot(matrix, q_vec)
            similarities = dot_products / (norms * q_norm)

            best_idx = int(np.argmax(similarities))
            best_sim = float(similarities[best_idx])

            if best_sim >= self.threshold:
                match = candidates[best_idx]
                match.hits += 1
                match.last_accessed = now
                self._total_hits += 1

                logger.info(
                    "Semantic Cache HIT (similarity=%.4f >= %.2f) for query: '%s'",
                    best_sim,
                    self.threshold,
                    match.query[:60],
                )

                # Return deep copy with cache metadata
                cached_data = deepcopy(match.response)
                meta = cached_data.setdefault("retrieval_metadata", {})
                meta["cached"] = True
                meta["cache_similarity"] = round(best_sim, 4)
                meta["cache_matched_query"] = match.query
                return cached_data

        return None

    def set(
        self,
        query: str,
        query_embedding: List[float],
        response_dict: Dict[str, Any],
        document_ids: Optional[List[str]] = None,
        owner_key: Optional[str] = None,
        route: Optional[str] = None,
    ) -> None:
        """
        Store a query, its embedding, and generated response into cache.
        """
        if not query_embedding or not response_dict:
            return

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return

        target_doc_scope = self._normalize_doc_ids(document_ids)
        now = time.time()

        entry = CachedEntry(
            query=query,
            embedding=q_vec,
            norm=q_norm,
            response=deepcopy(response_dict),
            document_ids=target_doc_scope,
            owner_key=owner_key,
            route=route,
            timestamp=now,
            last_accessed=now,
        )

        with self._lock:
            # Enforce max_entries capacity (LRU prune 10% oldest accessed)
            if len(self._entries) >= self.max_entries:
                self._prune_expired_or_lru(now)

            self._entries.append(entry)
            logger.info(
                "Stored in Semantic Cache: '%s' (total_entries=%d)",
                query[:60],
                len(self._entries),
            )

    def _prune_expired_or_lru(self, now: float) -> None:
        """Prune expired entries, or LRU prune the oldest 10% of entries."""
        # 1. Remove expired
        valid_entries = [e for e in self._entries if now - e.timestamp <= self.ttl]

        # 2. If still at/over capacity, drop 10% least recently accessed
        if len(valid_entries) >= self.max_entries:
            valid_entries.sort(key=lambda x: x.last_accessed)
            keep_count = int(self.max_entries * 0.9)
            valid_entries = valid_entries[-keep_count:]

        self._entries = valid_entries

    def invalidate_document(self, document_id: str) -> int:
        """Invalidate all cached entries whose scope contains this document."""
        doc_str = str(document_id)
        with self._lock:
            initial = len(self._entries)
            self._entries = [
                e for e in self._entries
                if not (e.document_ids and doc_str in e.document_ids)
            ]
            removed = initial - len(self._entries)
            if removed > 0:
                logger.info("Semantic cache: invalidated %d entries for document %s", removed, doc_str)
            return removed

    def invalidate_owner(self, owner_key: str) -> int:
        """Invalidate all cached entries for a given owner key."""
        with self._lock:
            initial = len(self._entries)
            self._entries = [e for e in self._entries if e.owner_key != owner_key]
            removed = initial - len(self._entries)
            if removed > 0:
                logger.info("Semantic cache: invalidated %d entries for owner %s", removed, owner_key)
            return removed

    def clear(self) -> None:
        """Clear all entries from cache."""
        with self._lock:
            self._entries.clear()
            self._total_lookups = 0
            self._total_hits = 0
            logger.info("Semantic cache cleared")

    def stats(self) -> Dict[str, Any]:
        """Return cache health and hit rate metrics."""
        with self._lock:
            hit_rate = (
                (self._total_hits / self._total_lookups) * 100
                if self._total_lookups > 0
                else 0.0
            )
            return {
                "total_entries": len(self._entries),
                "max_entries": self.max_entries,
                "threshold": self.threshold,
                "ttl_seconds": self.ttl,
                "total_lookups": self._total_lookups,
                "total_hits": self._total_hits,
                "hit_rate_pct": round(hit_rate, 2),
            }


# ── Global Singleton Accessor ───────────────────────────────
_cache_instance: Optional[SemanticCache] = None


def get_semantic_cache() -> SemanticCache:
    """Return the global SemanticCache singleton instance."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticCache()
    return _cache_instance


def reset_semantic_cache() -> None:
    """Reset the global SemanticCache singleton (useful for testing)."""
    global _cache_instance
    if _cache_instance is not None:
        _cache_instance.clear()
    _cache_instance = None
