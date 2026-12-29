"""
Model Routing & Intent Classifier — determines the execution path and model tier.

Phase 4 & Model Routing component:
- Classifies query intent: RAG, Structured Data, Visual, Agentic, Chitchat.
- Dynamically assigns model complexity tier: FAST (Tier 1), REASONING (Tier 2), VISION (Tier 3).
- Implements fast-path heuristics (<1ms) and fallback structured LLM classification.
"""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.generation.llm import get_llm

logger = logging.getLogger(__name__)


class RouteType(str, Enum):
    RAG = "rag"
    STRUCTURED_DATA = "structured_data"
    VISUAL = "visual"
    AGENTIC = "agentic"
    CHITCHAT = "chitchat"


class ModelTier(str, Enum):
    FAST = "fast"          # Tier 1: High speed, low cost (e.g., gpt-4o-mini, gemini-2.0-flash, llama-3.3-70b)
    REASONING = "reasoning"  # Tier 2: Deep logic, multi-hop synthesis (e.g., gpt-4o, gemini-1.5-pro, o3-mini)
    VISION = "vision"      # Tier 3: Multimodal image / chart perception


class RoutingDecision(BaseModel):
    route: RouteType = Field(description="The selected execution route.")
    model_tier: ModelTier = Field(default=ModelTier.FAST, description="Selected model complexity tier.")
    model_name: Optional[str] = Field(default=None, description="Resolved model name identifier.")
    needs_retrieval: bool = Field(default=True, description="Whether retrieval should be executed.")
    reasoning: str = Field(default="", description="Why this route and model tier were selected.")


class QueryRouter:
    """
    Intelligent query router and model tiering classifier.
    Determines execution pipeline and optimal LLM tier (Fast vs Reasoning vs Vision).
    """

    def __init__(self):
        self.settings = get_settings()

    async def classify_intent(
        self,
        query: str,
        available_document_types: Optional[List[str]] = None,
    ) -> RoutingDecision:
        """
        Classify query intent, select pipeline route, and determine model tier.

        Args:
            query: The user's input prompt.
            available_document_types: List of file extensions in context.

        Returns:
            RoutingDecision containing route, model_tier, needs_retrieval, and reasoning.
        """
        # If routing is disabled in settings, default to standard fast RAG
        if not self.settings.query_routing_enabled:
            return RoutingDecision(
                route=RouteType.RAG,
                model_tier=ModelTier.FAST,
                model_name=self.settings.llm_fast_model,
                needs_retrieval=True,
                reasoning="Query routing disabled; defaulted to standard fast RAG.",
            )

        # ── 1. Fast-path: Chitchat / Greetings (0ms) ──────────
        if self._looks_chitchat(query):
            logger.info("Fast-path intent: CHITCHAT (bypassing retrieval)")
            return RoutingDecision(
                route=RouteType.CHITCHAT,
                model_tier=ModelTier.FAST,
                model_name=self.settings.llm_fast_model,
                needs_retrieval=False,
                reasoning="User query is a conversational greeting or generic inquiry.",
            )

        # ── 2. Analyze Available Document Context ─────────────
        has_structured = False
        has_visual = False
        if available_document_types:
            has_structured = any(
                ext in [".csv", ".xlsx", ".xls"]
                for ext in available_document_types
            )
            has_visual = any(
                ext in [".png", ".jpg", ".jpeg"]
                for ext in available_document_types
            )

        # ── 3. Fast-path: Structured Tabular Data ──────────────
        if has_structured and self._looks_structured(query):
            logger.info("Fast-path intent: STRUCTURED_DATA (heuristic match)")
            return RoutingDecision(
                route=RouteType.STRUCTURED_DATA,
                model_tier=ModelTier.FAST,
                model_name=self.settings.llm_fast_model,
                needs_retrieval=False,
                reasoning="Query asks for tabular calculations or spreadsheet analytics.",
            )

        # ── 4. Fast-path: Visual & Charts ──────────────────────
        if has_visual and self._looks_visual(query):
            logger.info("Fast-path intent: VISUAL (heuristic match)")
            return RoutingDecision(
                route=RouteType.VISUAL,
                model_tier=ModelTier.VISION,
                model_name=self.settings.llm_vision_model,
                needs_retrieval=False,
                reasoning="Query targets charts, diagrams, or image content.",
            )

        # ── 5. Fast-path: Complex Multi-Hop / Comparison ───────
        if self._looks_complex(query):
            logger.info("Fast-path intent: AGENTIC (heuristic match, assigning REASONING tier)")
            return RoutingDecision(
                route=RouteType.AGENTIC,
                model_tier=ModelTier.REASONING,
                model_name=self.settings.llm_reasoning_model,
                needs_retrieval=True,
                reasoning="Query requires multi-hop comparison, cross-document synthesis, or deduction.",
            )

        # ── 6. Fast-path: Simple Factual Lookup (Text Docs Only) ─
        if available_document_types is not None and not has_structured and not has_visual:
            if len(query.split()) < 15 and not self._looks_complex(query):
                return RoutingDecision(
                    route=RouteType.RAG,
                    model_tier=ModelTier.FAST,
                    model_name=self.settings.llm_fast_model,
                    needs_retrieval=True,
                    reasoning="Standard concise factual question over text documents.",
                )

        # ── 7. Ambiguous Queries: LLM Intent Classifier ───────
        try:
            # Use fast model tier for classifying the query to minimize latency
            llm = get_llm(tier="fast")

            system_prompt = (
                "You are an intelligent Query & Model Routing Classifier for an enterprise RAG system.\n"
                "Classify the user query into the best route and model complexity tier.\n\n"
                "Routes:\n"
                "- 'chitchat': Greetings, casual talk, or queries needing no documents (e.g. 'hi', 'thank you').\n"
                "- 'structured_data': Numerical or tabular calculations over CSV/Excel.\n"
                "- 'visual': Visual understanding of charts, diagrams, or images.\n"
                "- 'agentic': Complex multi-step reasoning, comparison across multiple documents, or research.\n"
                "- 'rag': Standard document question-answering and summaries.\n\n"
                "Model Tiers:\n"
                "- 'fast': For simple lookups, factual Q&A, and chitchat (low cost, ultra-fast).\n"
                "- 'reasoning': For deep analysis, complex deductions, or agentic planning (frontier reasoning).\n"
                "- 'vision': For image/chart perception.\n\n"
                f"Context: Structured files present? {'Yes' if has_structured else 'No'}. "
                f"Image files present? {'Yes' if has_visual else 'No'}.\n\n"
                "Respond in valid JSON:\n"
                '{"route": "rag"|"structured_data"|"visual"|"agentic"|"chitchat", '
                '"model_tier": "fast"|"reasoning"|"vision", '
                '"needs_retrieval": true|false, '
                '"reasoning": "brief explanation"}'
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}"},
            ]

            response_text = await llm.generate(
                messages,
                temperature=0.0,
                max_tokens=200,
                response_format={"type": "json_object"},
            )

            data = json.loads(response_text)
            route = RouteType(data.get("route", "rag").lower())
            model_tier = ModelTier(data.get("model_tier", "fast").lower())
            needs_retrieval = bool(data.get("needs_retrieval", route != RouteType.CHITCHAT))
            reasoning = str(data.get("reasoning", ""))

            # Sanity guardrails against unavailable modalities
            if route == RouteType.STRUCTURED_DATA and not has_structured:
                route = RouteType.RAG
            if route == RouteType.VISUAL and not has_visual:
                route = RouteType.RAG

            # Resolve model name based on tier
            resolved_model = (
                self.settings.llm_reasoning_model if model_tier == ModelTier.REASONING
                else (self.settings.llm_vision_model if model_tier == ModelTier.VISION else self.settings.llm_fast_model)
            )

            decision = RoutingDecision(
                route=route,
                model_tier=model_tier,
                model_name=resolved_model,
                needs_retrieval=needs_retrieval,
                reasoning=reasoning,
            )
            logger.info(
                "Intent Classifier routed to %s (tier=%s, model=%s): %s",
                decision.route,
                decision.model_tier,
                decision.model_name,
                decision.reasoning,
            )
            return decision

        except Exception as e:
            logger.warning("LLM intent classification failed, defaulting to fast RAG: %s", e)
            return RoutingDecision(
                route=RouteType.RAG,
                model_tier=ModelTier.FAST,
                model_name=self.settings.llm_fast_model,
                needs_retrieval=True,
                reasoning="Classifier fallback after exception.",
            )

    async def route_query(
        self,
        query: str,
        available_document_types: Optional[List[str]] = None,
    ) -> RouteType:
        """Backward-compatible helper returning RouteType directly."""
        decision = await self.classify_intent(query, available_document_types)
        return decision.route

    @staticmethod
    def _looks_chitchat(query: str) -> bool:
        """Fast heuristic check for conversational greetings and chitchat."""
        clean = query.strip().lower().rstrip("?!.,")
        chitchat_exact = {
            "hi", "hello", "hey", "hola", "greetings", "good morning",
            "good afternoon", "good evening", "how are you", "who are you",
            "what can you do", "help", "help me", "thanks", "thank you",
            "bye", "goodbye", "cool", "awesome", "ok", "okay",
        }
        if clean in chitchat_exact:
            return True
        return clean.startswith(("hello ", "hi ", "hey ", "good morning", "thank you")) and len(clean.split()) <= 4

    @staticmethod
    def _looks_complex(query: str) -> bool:
        """Quick heuristic check for multi-hop or comparison queries."""
        lower = query.lower()
        complexity_signals = [
            "compare", "comparison", "versus", " vs ",
            "difference between", "relate", "relationship",
            "across", "multiple", "both", "each",
            "step by step", "research", "analyze in detail",
            "how does * relate to", "what caused", "contradict", "trade-off",
        ]
        return any(signal in lower for signal in complexity_signals)

    @staticmethod
    def _looks_structured(query: str) -> bool:
        """Quick heuristic for numerical/analytical queries suited to pandas."""
        lower = query.lower()
        structured_signals = [
            "total", "average", "mean", "median", "sum", "count",
            "how many", "percentage", "max", "min", "highest", "lowest",
            "top ", "bottom ", "rank", "sort", "group by", "aggregate",
            "calculate", "compute", "spreadsheet", "column",
        ]
        return any(signal in lower for signal in structured_signals)

    @staticmethod
    def _looks_visual(query: str) -> bool:
        """Quick heuristic for visual/image-related queries."""
        lower = query.lower()
        visual_signals = [
            "image", "picture", "photo", "chart", "graph", "diagram",
            "screenshot", "visual", "figure", "drawing", "illustration",
            "what does the chart", "describe the diagram", "trend in the graph",
        ]
        return any(signal in lower for signal in visual_signals)


# ── Singleton accessor ──────────────────────────────────────
_query_router: Optional[QueryRouter] = None


def get_query_router() -> QueryRouter:
    """Return a cached QueryRouter singleton."""
    global _query_router
    if _query_router is None:
        _query_router = QueryRouter()
    return _query_router
