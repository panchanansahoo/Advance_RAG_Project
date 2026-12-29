"""Unit tests for Model Routing Intent Classifier and LLM Factory Tiering."""

import unittest
from unittest.mock import MagicMock, patch

from backend.routing.query_router import (
    QueryRouter,
    RouteType,
    ModelTier,
    RoutingDecision,
)
from backend.generation.llm.factory import get_llm, reset_llm_cache
from backend.config import get_settings


class TestModelRoutingIntentClassifier(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.router = QueryRouter()
        reset_llm_cache()

    def test_fast_path_chitchat(self):
        queries = ["hi", "Hello!", "hey", "Good morning", "Thank you", "how are you?"]
        for q in queries:
            self.assertTrue(self.router._looks_chitchat(q), f"Failed for {q}")

    async def test_classify_chitchat_decision(self):
        decision = await self.router.classify_intent("Hello there!")
        self.assertEqual(decision.route, RouteType.CHITCHAT)
        self.assertEqual(decision.model_tier, ModelTier.FAST)
        self.assertFalse(decision.needs_retrieval)

    async def test_classify_structured_data_heuristic(self):
        decision = await self.router.classify_intent(
            "What is the average and total salary in the company?",
            available_document_types=[".csv", ".pdf"],
        )
        self.assertEqual(decision.route, RouteType.STRUCTURED_DATA)
        self.assertEqual(decision.model_tier, ModelTier.FAST)
        self.assertFalse(decision.needs_retrieval)

    async def test_classify_visual_heuristic(self):
        decision = await self.router.classify_intent(
            "What does the trend in the bar chart look like?",
            available_document_types=[".png", ".pdf"],
        )
        self.assertEqual(decision.route, RouteType.VISUAL)
        self.assertEqual(decision.model_tier, ModelTier.VISION)
        self.assertFalse(decision.needs_retrieval)

    async def test_classify_complex_agentic_heuristic(self):
        decision = await self.router.classify_intent(
            "Compare the revenue in report 1 versus report 2 across all quarters",
            available_document_types=[".pdf"],
        )
        self.assertEqual(decision.route, RouteType.AGENTIC)
        self.assertEqual(decision.model_tier, ModelTier.REASONING)
        self.assertTrue(decision.needs_retrieval)

    async def test_classify_simple_factual_rag(self):
        decision = await self.router.classify_intent(
            "What is machine learning?",
            available_document_types=[".pdf"],
        )
        self.assertEqual(decision.route, RouteType.RAG)
        self.assertEqual(decision.model_tier, ModelTier.FAST)
        self.assertTrue(decision.needs_retrieval)

    async def test_llm_classification_fallback(self):
        from unittest.mock import AsyncMock

        mock_llm = MagicMock()
        mock_llm.generate = AsyncMock(
            return_value='{"route": "agentic", "model_tier": "reasoning", "needs_retrieval": true, "reasoning": "multi-hop"}'
        )

        with patch("backend.routing.query_router.get_llm", return_value=mock_llm), \
             patch.object(self.router, "_looks_chitchat", return_value=False), \
             patch.object(self.router, "_looks_structured", return_value=False), \
             patch.object(self.router, "_looks_visual", return_value=False), \
             patch.object(self.router, "_looks_complex", return_value=False):

            # Multi-word query with mixed files triggers LLM classification
            decision = await self.router.classify_intent(
                "An ambiguous in-depth question that spans several paragraphs of context",
                available_document_types=[".csv", ".png", ".pdf"],
            )
            self.assertEqual(decision.route, RouteType.AGENTIC)
            self.assertEqual(decision.model_tier, ModelTier.REASONING)
            self.assertTrue(decision.needs_retrieval)

    def test_llm_factory_tier_resolution(self):
        reset_llm_cache()
        settings = get_settings()

        with patch.object(settings, "llm_provider", "openai"), \
             patch.object(settings, "llm_fast_model", "gpt-4o-mini"), \
             patch.object(settings, "llm_reasoning_model", "gpt-4o"), \
             patch.object(settings, "openai_api_key", MagicMock(get_secret_value=lambda: "sk-mock-key")):

            fast_llm = get_llm(tier="fast")
            self.assertEqual(fast_llm.model_name, "gpt-4o-mini")

            reasoning_llm = get_llm(tier="reasoning")
            self.assertEqual(reasoning_llm.model_name, "gpt-4o")

        reset_llm_cache()


if __name__ == "__main__":
    unittest.main()
