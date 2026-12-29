"""Unit tests for Semantic Cache."""

import time
import unittest
import numpy as np

from backend.retrieval.semantic_cache import SemanticCache, CachedEntry


class TestSemanticCache(unittest.TestCase):

    def setUp(self):
        # Create an isolated cache instance with 0.90 threshold and 10 max entries
        self.cache = SemanticCache(
            similarity_threshold=0.90,
            ttl_seconds=3600,
            max_entries=10,
        )

    def test_cache_miss_when_empty(self):
        emb = [1.0, 0.0, 0.0]
        res = self.cache.get(emb)
        self.assertIsNone(res)

    def test_cache_hit_identical_vector(self):
        emb = [1.0, 0.0, 0.0]
        response_data = {
            "answer": "Revenue is 50M",
            "query": "what is revenue?",
            "citations": [],
            "retrieval_metadata": {"route": "rag"},
        }
        self.cache.set(
            query="what is revenue?",
            query_embedding=emb,
            response_dict=response_data,
        )

        hit = self.cache.get(emb)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["answer"], "Revenue is 50M")
        self.assertTrue(hit["retrieval_metadata"]["cached"])
        self.assertEqual(hit["retrieval_metadata"]["cache_similarity"], 1.0)
        self.assertEqual(hit["retrieval_metadata"]["cache_matched_query"], "what is revenue?")

    def test_cache_hit_similar_vector(self):
        # Angle of ~11 degrees gives cosine similarity ~ 0.98 (> 0.90)
        emb1 = [1.0, 0.0, 0.0]
        emb2 = [0.98, 0.2, 0.0]

        response_data = {
            "answer": "Overfitting occurs when model memorizes training data.",
            "query": "explain overfitting",
            "citations": [],
            "retrieval_metadata": {"route": "rag"},
        }
        self.cache.set("explain overfitting", emb1, response_data)

        hit = self.cache.get(emb2)
        self.assertIsNotNone(hit)
        self.assertGreaterEqual(hit["retrieval_metadata"]["cache_similarity"], 0.90)
        self.assertEqual(hit["answer"], response_data["answer"])

    def test_cache_miss_dissimilar_vector(self):
        # Orthogonal vector (similarity 0.0)
        emb1 = [1.0, 0.0, 0.0]
        emb2 = [0.0, 1.0, 0.0]

        self.cache.set("query 1", emb1, {"answer": "ans 1", "retrieval_metadata": {}})
        hit = self.cache.get(emb2)
        self.assertIsNone(hit)

    def test_multi_tenancy_isolation(self):
        emb = [1.0, 0.0, 0.0]
        self.cache.set(
            query="my private query",
            query_embedding=emb,
            response_dict={"answer": "private info", "retrieval_metadata": {}},
            owner_key="user_alice",
        )

        # Bob should not hit Alice's private cache
        hit_bob = self.cache.get(emb, owner_key="user_bob")
        self.assertIsNone(hit_bob)

        # Alice should hit her own cache
        hit_alice = self.cache.get(emb, owner_key="user_alice")
        self.assertIsNotNone(hit_alice)

    def test_document_scope_isolation(self):
        emb = [1.0, 0.0, 0.0]
        self.cache.set(
            query="summary",
            query_embedding=emb,
            response_dict={"answer": "Doc 1 summary", "retrieval_metadata": {}},
            document_ids=["doc_1"],
        )

        # Querying with different document scope must miss
        hit_diff = self.cache.get(emb, document_ids=["doc_2"])
        self.assertIsNone(hit_diff)

        # Querying with matching document scope must hit
        hit_same = self.cache.get(emb, document_ids=["doc_1"])
        self.assertIsNotNone(hit_same)

    def test_ttl_expiration(self):
        short_cache = SemanticCache(ttl_seconds=0.01)
        emb = [1.0, 0.0, 0.0]
        short_cache.set("test query", emb, {"answer": "fast", "retrieval_metadata": {}})

        time.sleep(0.02)
        hit = short_cache.get(emb)
        self.assertIsNone(hit)

    def test_document_invalidation(self):
        emb = [1.0, 0.0, 0.0]
        self.cache.set(
            query="summary",
            query_embedding=emb,
            response_dict={"answer": "content", "retrieval_metadata": {}},
            document_ids=["target_doc", "other_doc"],
        )

        removed = self.cache.invalidate_document("target_doc")
        self.assertEqual(removed, 1)

        hit = self.cache.get(emb, document_ids=["target_doc", "other_doc"])
        self.assertIsNone(hit)

    def test_cache_stats_and_clear(self):
        emb = [1.0, 0.0, 0.0]
        self.cache.set("query 1", emb, {"answer": "1", "retrieval_metadata": {}})
        self.cache.get(emb)  # hit
        self.cache.get([0.0, 1.0, 0.0])  # miss

        stats = self.cache.stats()
        self.assertEqual(stats["total_entries"], 1)
        self.assertEqual(stats["total_lookups"], 2)
        self.assertEqual(stats["total_hits"], 1)
        self.assertEqual(stats["hit_rate_pct"], 50.0)

        self.cache.clear()
        self.assertEqual(self.cache.stats()["total_entries"], 0)


if __name__ == "__main__":
    unittest.main()
