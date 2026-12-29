"""
Conversation Memory Manager — implements PRD §20 memory strategies.

Provides three memory tiers:
1. Short-term: Last N raw messages (existing behavior)
2. Summary: LLM-generated summaries of older messages
3. Relevant: Combination of summary + recent messages for the LLM prompt

Task 3.3 component.
"""

from __future__ import annotations

import logging
from typing import Optional

from backend.config import get_settings
from backend.generation.llm import get_llm

logger = logging.getLogger(__name__)

# Threshold: summarize when conversation exceeds this many messages
SUMMARY_THRESHOLD = 12
RECENT_MESSAGES_COUNT = 6  # Keep last N messages as raw context


class ConversationMemoryManager:
    """
    Manages conversation context with short-term memory and
    progressive summarization for long conversations (PRD §20).
    """

    def __init__(self):
        self.settings = get_settings()

    async def build_context(
        self,
        messages: list,
        existing_summary: Optional[str] = None,
        messages_to_summarize: Optional[list] = None,
    ) -> tuple[str, Optional[str], bool]:
        """
        Build context from a persisted summary, new older messages, and recent messages.

        The caller supplies only messages not already covered by the summary.

        Args:
            messages: Recent messages, ordered oldest first.
            existing_summary: Previously generated summary (if any).
            messages_to_summarize: Older messages not yet covered by the summary.

        Returns:
            Context string, updated summary, and whether summarization succeeded.
        """
        older = messages_to_summarize or []
        updated_summary = existing_summary
        summary_succeeded = False
        if older:
            generated_summary = await self._generate_summary(older, existing_summary)
            if generated_summary is not None:
                updated_summary = generated_summary
                summary_succeeded = True

        context_parts = []
        if updated_summary:
            context_parts.append(
                f"**Conversation Summary** (covers earlier messages):\n{updated_summary}"
            )
        if older and not summary_succeeded:
            context_parts.append(
                "**Earlier Messages (summary unavailable):**\n"
                + self._format_messages(older)
            )
        if messages:
            context_parts.append(
                "**Recent Messages:**\n" + self._format_messages(messages)
                if older or updated_summary
                else self._format_messages(messages)
            )

        return "\n\n---\n\n".join(context_parts), updated_summary, summary_succeeded

    async def _generate_summary(
        self,
        older_messages: list,
        existing_summary: Optional[str] = None,
    ) -> Optional[str]:
        """
        Generate a progressive summary of older conversation messages.

        If an existing summary is provided, it's updated with the new messages
        rather than regenerated from scratch (progressive summarization).
        """
        llm = get_llm()

        messages_text = self._format_messages(older_messages)

        if existing_summary:
            system_prompt = (
                "You are a conversation summarizer. You have a previous summary of an "
                "ongoing conversation and new messages to incorporate. "
                "Update the summary to include the new information while keeping it concise.\n\n"
                "Rules:\n"
                "1. Preserve key facts, decisions, and context from the previous summary\n"
                "2. Add new important information from the recent messages\n"
                "3. Keep the summary under 200 words\n"
                "4. Focus on information that would be useful for answering future questions\n"
                "5. Return ONLY the updated summary, nothing else"
            )
            user_prompt = (
                f"Previous Summary:\n{existing_summary}\n\n"
                f"New Messages to Incorporate:\n{messages_text}"
            )
        else:
            system_prompt = (
                "You are a conversation summarizer. Summarize the following conversation "
                "into a concise summary that captures:\n"
                "1. The main topics discussed\n"
                "2. Key questions asked and answers given\n"
                "3. Any important facts, decisions, or context\n"
                "4. Keep the summary under 200 words\n"
                "5. Return ONLY the summary, nothing else"
            )
            user_prompt = f"Conversation to summarize:\n{messages_text}"

        try:
            summary = await llm.generate(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=300,
            )
            logger.info(
                "Conversation summary generated (%d chars from %d messages)",
                len(summary),
                len(older_messages),
            )
            return summary.strip() or None
        except Exception as e:
            logger.warning("Failed to generate conversation summary: %s", e)
            return None

    @staticmethod
    def _format_messages(messages: list) -> str:
        """Format a list of messages into a readable string."""
        parts = []
        for msg in messages:
            role = getattr(msg, "role", "user")
            content = getattr(msg, "content", str(msg))
            label = "User" if role == "user" else "Assistant"
            parts.append(f"**{label}**: {content}")
        return "\n\n".join(parts)
