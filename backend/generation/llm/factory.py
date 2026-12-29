"""Factory for creating and caching configured LLM providers and model tiers."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

from backend.config import get_settings
from backend.generation.llm.base import BaseLLM

logger = logging.getLogger(__name__)

# Keyed by (provider, model_name)
_instances: Dict[Tuple[str, str], BaseLLM] = {}


def get_llm(
    model_name: Optional[str] = None,
    provider: Optional[str] = None,
    tier: Optional[str] = None,
) -> BaseLLM:
    """
    Return a cached LLM provider based on settings or model tier.

    Args:
        model_name: Specific model to use (e.g., 'gpt-4o', 'gpt-4o-mini').
        provider: Provider to use ('openai', 'gemini', 'groq').
        tier: Complexity tier ('fast', 'reasoning', 'vision').

    Returns:
        BaseLLM instance configured for the specified model or tier.
    """
    settings = get_settings()

    # Resolve provider and model based on tier if specified
    resolved_provider = provider
    resolved_model = model_name

    if tier:
        tier_lower = str(tier).lower()
        if "reasoning" in tier_lower:
            resolved_model = resolved_model or settings.llm_reasoning_model
            resolved_provider = resolved_provider or settings.llm_reasoning_provider or settings.llm_provider
        elif "vision" in tier_lower:
            resolved_model = resolved_model or settings.llm_vision_model
            resolved_provider = resolved_provider or settings.vlm_provider or settings.llm_provider
        elif "fast" in tier_lower:
            resolved_model = resolved_model or settings.llm_fast_model
            resolved_provider = resolved_provider or settings.llm_fast_provider or settings.llm_provider

    # Fallback to default configured provider and model
    resolved_provider = (resolved_provider or settings.llm_provider).lower()
    resolved_model = resolved_model or settings.llm_model

    cache_key = (resolved_provider, resolved_model)
    if cache_key in _instances:
        return _instances[cache_key]

    instance: BaseLLM

    if resolved_provider == "gemini":
        from backend.generation.llm.gemini_llm import GeminiLLM

        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required for Gemini LLM")
        instance = GeminiLLM(
            api_key=settings.google_api_key.get_secret_value(),
            model=resolved_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    elif resolved_provider == "groq":
        from backend.generation.llm.groq_llm import GroqLLM

        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required for Groq LLM")
        instance = GroqLLM(
            api_key=settings.groq_api_key.get_secret_value(),
            model=resolved_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    else:  # default: openai
        from backend.generation.llm.openai_llm import OpenAILLM

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI LLM")
        instance = OpenAILLM(
            api_key=settings.openai_api_key.get_secret_value(),
            model=resolved_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    logger.info("Initialized LLM: provider=%s, model=%s (tier=%s)", resolved_provider, resolved_model, tier)
    _instances[cache_key] = instance
    return instance


def reset_llm_cache() -> None:
    """Clear all cached LLM instances."""
    global _instances
    _instances.clear()

