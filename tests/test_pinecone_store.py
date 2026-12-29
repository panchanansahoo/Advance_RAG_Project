"""Unit tests for PineconeVectorStore using unittest & unittest.mock."""

import unittest
from unittest.mock import MagicMock, patch
from backend.retrieval.vector_store.pinecone_store import PineconeVectorStore
from backend.retrieval.vector_store.base import VectorSearchResult


class TestPineconeVectorStore(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.store = PineconeVectorStore(
            api_key="test-key-12345",
            index_name="test-rag",
            cloud="aws",
            region="us-east-1",
            namespace="test-ns",
        )

    def test_sanitize_metadata(self):
        raw = {
            "str_field": "hello",
            "int_field": 42,
            "float_field": 3.14,
            "bool_field": True,
            "none_field": None,
            "list_str": ["a", "b", "c"],
            "list_mixed": ["a", 1, None],
            "dict_field": {"nested": "value"},
        }
        clean = self.store._sanitize_metadata(raw)

        self.assertEqual(clean["str_field"], "hello")
        self.assertEqual(clean["int_field"], 42)
        self.assertEqual(clean["float_field"], 3.14)
        self.assertTrue(clean["bool_field"])
        self.assertNotIn("none_field", clean)
        self.assertEqual(clean["list_str"], ["a", "b", "c"])
        self.assertEqual(clean["list_mixed"], ["a", "1"])
        self.assertEqual(clean["dict_field"], "{'nested': 'value'}")

    def test_build_filter(self):
        # Single value filter
        f1 = self.store._build_filter({"document_id": "doc-123"})
        self.assertEqual(f1, {"document_id": {"$eq": "doc-123"}})

        # List with one item -> $eq
        f2 = self.store._build_filter({"document_id": ["doc-123"]})
        self.assertEqual(f2, {"document_id": {"$eq": "doc-123"}})

        # List with multiple items -> $in
        f3 = self.store._build_filter({"document_id": ["doc-1", "doc-2"]})
        self.assertEqual(f3, {"document_id": {"$in": ["doc-1", "doc-2"]}})

        # Number filter
        f4 = self.store._build_filter({"page_number": 5})
        self.assertEqual(f4, {"page_number": {"$eq": 5}})

        # Empty filter
        self.assertIsNone(self.store._build_filter({}))
        self.assertIsNone(self.store._build_filter(None))

    async def test_pinecone_initialize_creates_index(self):
        mock_pc = MagicMock()
        mock_pc.has_index.return_value = False
        mock_desc = MagicMock()
        mock_desc.status = {"ready": True}
        mock_pc.describe_index.return_value = mock_desc
        mock_index = MagicMock()
        mock_pc.Index.return_value = mock_index

        with patch.object(self.store, "_get_client", return_value=mock_pc):
            await self.store.initialize(collection_name="test-rag", dimension=384)

            mock_pc.has_index.assert_called_once_with("test-rag")
            mock_pc.create_index.assert_called_once()
            mock_pc.Index.assert_called_once_with("test-rag")
            self.assertEqual(self.store._index, mock_index)

    async def test_pinecone_add_and_upsert(self):
        mock_index = MagicMock()
        self.store._index = mock_index

        ids = ["id-1", "id-2"]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]
        payloads = [{"content": "text 1"}, {"content": "text 2"}]

        await self.store.add(ids=ids, embeddings=embeddings, payloads=payloads)

        mock_index.upsert.assert_called_once()
        call_kwargs = mock_index.upsert.call_args[1]
        self.assertEqual(len(call_kwargs["vectors"]), 2)
        self.assertEqual(call_kwargs["namespace"], "test-ns")
        self.assertEqual(call_kwargs["vectors"][0]["id"], "id-1")
        self.assertEqual(call_kwargs["vectors"][0]["metadata"]["content"], "text 1")

    async def test_pinecone_search(self):
        mock_index = MagicMock()
        self.store._index = mock_index

        mock_match1 = MagicMock()
        mock_match1.id = "doc-1"
        mock_match1.score = 0.95
        mock_match1.metadata = {"content": "hello world"}

        mock_res = MagicMock()
        mock_res.matches = [mock_match1]
        mock_index.query.return_value = mock_res

        results = await self.store.search(
            query_embedding=[0.1, 0.2],
            top_k=3,
            filters={"document_id": "doc-1"},
        )

        mock_index.query.assert_called_once_with(
            vector=[0.1, 0.2],
            top_k=3,
            include_metadata=True,
            namespace="test-ns",
            filter={"document_id": {"$eq": "doc-1"}},
        )
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], VectorSearchResult)
        self.assertEqual(results[0].id, "doc-1")
        self.assertEqual(results[0].score, 0.95)
        self.assertEqual(results[0].payload, {"content": "hello world"})

    async def test_pinecone_delete(self):
        mock_index = MagicMock()
        self.store._index = mock_index

        await self.store.delete(["id-1", "id-2"])
        mock_index.delete.assert_called_once_with(ids=["id-1", "id-2"], namespace="test-ns")

    async def test_pinecone_delete_by_filter(self):
        mock_index = MagicMock()
        self.store._index = mock_index

        await self.store.delete_by_filter({"document_id": "doc-1"})
        mock_index.delete.assert_called_once_with(
            filter={"document_id": {"$eq": "doc-1"}},
            namespace="test-ns",
        )

    async def test_pinecone_count(self):
        mock_index = MagicMock()
        self.store._index = mock_index

        mock_stats = MagicMock()
        mock_ns_stat = MagicMock()
        mock_ns_stat.vector_count = 142
        mock_stats.namespaces = {"test-ns": mock_ns_stat}
        mock_stats.total_vector_count = 500
        mock_index.describe_index_stats.return_value = mock_stats

        count = await self.store.count()
        self.assertEqual(count, 142)

    def test_factory_pinecone_missing_api_key(self):
        from backend.retrieval.vector_store.factory import get_vector_store, reset_vector_store
        from backend.config import get_settings

        reset_vector_store()
        settings = get_settings()

        with patch.object(settings, "vector_db_provider", "pinecone"), \
             patch.object(settings, "pinecone_api_key", None):
            with self.assertRaises(ValueError) as ctx:
                get_vector_store()
            self.assertIn("PINECONE_API_KEY must be configured", str(ctx.exception))
        reset_vector_store()

    def test_factory_pinecone_configured(self):
        from backend.retrieval.vector_store.factory import get_vector_store, reset_vector_store
        from backend.config import get_settings
        from pydantic import SecretStr

        reset_vector_store()
        settings = get_settings()

        with patch.object(settings, "vector_db_provider", "pinecone"), \
             patch.object(settings, "pinecone_api_key", SecretStr("test-pinecone-key")), \
             patch.object(settings, "pinecone_index", "custom-index"):
            store = get_vector_store()
            self.assertIsInstance(store, PineconeVectorStore)
            self.assertEqual(store.index_name, "custom-index")
        reset_vector_store()


if __name__ == "__main__":
    unittest.main()
