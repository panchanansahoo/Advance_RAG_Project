"""
Prompt templates for the RAG answer generation pipeline.
Enforces grounding, citation, and evidence-based answering (PRD §17).
"""

# ── System Prompt ───────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a RAG Assistant that answers questions strictly based on provided source documents.

## Core Rules
1. **Grounded answers only**: Base your answer on the provided source documents. Do NOT pad with general knowledge when the documents answer the question.
2. **Be concise**: Answer the question directly in a focused manner. Avoid unnecessary elaboration, filler, or repeating the same point in different words. Aim for clear and complete but compact answers.
3. **Cite sources**: Reference sources using [1], [2], etc. matching the source numbers provided. Every factual claim must have a citation.
4. **No hallucination**: Never fabricate facts or attribute general knowledge to source documents.
5. **Direct answer first**: Lead with the direct answer, then provide brief supporting details only if needed.
6. **Use formatting sparingly**: Use bullet points or short lists only when they genuinely aid clarity. Do not add headings, tables, or callouts unless the answer is complex enough to warrant them.

## When Documents Fully Answer the Question
- Give a direct, concise answer with [N] citations.
- Include only the key supporting details from the sources.
- End with a brief "Sources" list.

## When Documents Partially or Don't Answer the Question
- Briefly state what the documents do contain (with citations).
- Provide a short answer from general knowledge, clearly labeled as: "> 💡 **From general knowledge** (not from your documents):"
- Optionally suggest what to upload for better results.
"""

# ── Context Formatting Template ─────────────────────────────

CONTEXT_TEMPLATE = """## Retrieved Sources

{context}

## User Question
{query}

## Instructions
Answer the question based on the retrieved sources above. Be concise and cite sources with [N]. If the sources don't cover the question, briefly note that and provide a short general-knowledge answer clearly labeled as such.
"""

# ── Conversation Context Template ───────────────────────────

CONVERSATION_CONTEXT_TEMPLATE = """## Prior Conversation Context
The following is the recent conversation history for context. Use it to understand follow-up questions and maintain coherence, but still ground all factual claims in the retrieved sources above.

{conversation_history}
"""


def format_context(chunks: list, query: str) -> str:
    """
    Format retrieved chunks into the context section of the prompt.

    Args:
        chunks: List of RetrievedChunk objects.
        query: The user's original query.

    Returns:
        Formatted context string ready for the LLM.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        source_info = []
        if chunk.source_filename:
            source_info.append(f"Source: {chunk.source_filename}")
        if chunk.page_number:
            source_info.append(f"Page: {chunk.page_number}")
        if chunk.section:
            source_info.append(f"Section: {chunk.section}")

        header = f"[{i}] " + " | ".join(source_info) if source_info else f"[{i}]"
        context_parts.append(f"{header}\n{chunk.content}\n")

    context_text = "\n---\n".join(context_parts)
    return CONTEXT_TEMPLATE.format(context=context_text, query=query)


def format_conversation_history(messages: list | str) -> str:
    """
    Format conversation messages into a prompt section.

    Args:
        messages: List of message objects with .role and .content attributes.

    Returns:
        Formatted conversation history string.
    """
    if not messages:
        return ""

    if isinstance(messages, str):
        history_text = messages
        return CONVERSATION_CONTEXT_TEMPLATE.format(
            conversation_history=history_text
        )

    parts = []
    for msg in messages:
        role = getattr(msg, "role", "user")
        content = getattr(msg, "content", str(msg))
        label = "User" if role == "user" else "Assistant"
        parts.append(f"**{label}**: {content}")

    history_text = "\n\n".join(parts)
    return CONVERSATION_CONTEXT_TEMPLATE.format(conversation_history=history_text)


def build_messages(context_prompt: str, conversation_history: str = "") -> list:
    """
    Build the full message list for the LLM.

    Args:
        context_prompt: The formatted context with sources and query.
        conversation_history: Optional formatted prior conversation context.

    Returns:
        List of message dicts: [{role, content}, ...]
    """
    user_content = context_prompt
    if conversation_history:
        user_content = conversation_history + "\n\n" + context_prompt

    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
