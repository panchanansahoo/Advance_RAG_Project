"""
Query API router — the main QA endpoint.

Handles all 4 route types (PRD §11):
  RAG | Structured Data | Visual | Agentic

Task 1.3: Routes visual and agentic queries to their respective handlers.
Task 1.4: Passes full retrieved chunks (not truncated snippets) to verification.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Request, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_
from slowapi import Limiter
from slowapi.util import get_remote_address

from backend.database.connection import get_db
from backend.database.models import Document
from backend.database.models import UsageEvent
from backend.database.repositories.conversation_repo import ConversationRepository
from backend.generation.service import GenerationService
from backend.schemas.queries import QueryRequest, QueryResponse
from backend.routing.query_router import QueryRouter, RouteType
from backend.agent.pandas_agent import PandasAgent
from backend.api.auth import enforce_question_access, get_user_key

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Query"])

# ── Rate Limiting ───────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)


def _is_exempt_from_rate_limit(request: Request) -> bool:
    from backend.config import get_settings
    secret = request.headers.get("X-Internal-Secret")
    return bool(secret and secret == get_settings().auth_secret)


def _parse_bool_header(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in ("true", "1", "yes"):
        return True
    if normalized in ("false", "0", "no"):
        return False
    return None


def _parse_benchmark_overrides(request: Request, settings) -> tuple[dict, Optional[bool]]:
    """Parse per-request retrieval/verification overrides for internal benchmark runs only."""
    secret = request.headers.get("X-Internal-Secret")
    if not (secret and secret == settings.auth_secret):
        return {}, None

    retrieval_overrides: dict = {}
    strategy = request.headers.get("X-Retrieval-Strategy")
    if strategy and strategy.strip().lower() in ("vector", "bm25", "hybrid"):
        retrieval_overrides["retrieval_strategy"] = strategy.strip().lower()

    reranker_opt = _parse_bool_header(request.headers.get("X-Reranker-Enabled"))
    if reranker_opt is not None:
        retrieval_overrides["reranker_enabled"] = reranker_opt

    rewrite_opt = _parse_bool_header(request.headers.get("X-Query-Rewriting-Enabled"))
    if rewrite_opt is not None:
        retrieval_overrides["query_rewriting_enabled"] = rewrite_opt

    compress_opt = _parse_bool_header(request.headers.get("X-Context-Compression-Enabled"))
    if compress_opt is not None:
        retrieval_overrides["context_compression_enabled"] = compress_opt

    verify_opt = _parse_bool_header(request.headers.get("X-Verification-Enabled"))
    return retrieval_overrides, verify_opt


async def _load_conversation_context(
    conv_repo: ConversationRepository,
    conversation_id: uuid.UUID,
    owner_key: Optional[str],
) -> str:
    from backend.generation.memory import (
        RECENT_MESSAGES_COUNT,
        SUMMARY_THRESHOLD,
        ConversationMemoryManager,
    )

    conversation, pending_messages, recent_messages, _ = (
        await conv_repo.get_memory_data(
            conversation_id,
            owner_key=owner_key,
            summary_threshold=SUMMARY_THRESHOLD,
            recent_count=RECENT_MESSAGES_COUNT,
        )
    )
    if conversation is None:
        return ""

    memory_manager = ConversationMemoryManager()
    context, summary, summary_succeeded = await memory_manager.build_context(
        recent_messages,
        existing_summary=conversation.memory_summary,
        messages_to_summarize=pending_messages,
    )
    if summary_succeeded and summary:
        try:
            await conv_repo.update_memory_summary(
                conversation,
                summary,
                (conversation.memory_message_count or 0) + len(pending_messages),
            )
        except Exception as exc:
            await conv_repo.session.rollback()
            logger.warning("Failed to persist conversation summary: %s", exc)
    return context


@router.post("/query", response_model=QueryResponse)
@limiter.limit("10/minute", exempt_when=_is_exempt_from_rate_limit)
async def query(request_obj: QueryRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    """
    Ask a question and get a grounded answer with citations.
    Phase 4: Routes query to RAG, Pandas Agent, Visual, or Agentic based on context and intent.
    Phase 6: Agentic RAG with iterative tool use, decomposition, and self-correction.
    Phase 7: Verification and contradiction detection.
    §20: Conversation memory — loads and saves messages.
    """
    try:
        await enforce_question_access(request, response)
        owner_key = await get_user_key(request, response)
        from backend.api.usage import enforce_usage_limits
        await enforce_usage_limits(db, owner_key)

        from backend.config import get_settings
        settings = get_settings()

        # Guardrails: Input Safety & PII Masking
        if getattr(settings, "guardrails_enabled", True):
            from backend.security.guardrails import get_guardrails
            guard = get_guardrails()
            safety = guard.check_input(request_obj.query)
            if not safety.is_safe:
                logger.warning("Query rejected by input guardrail: %s", safety.violations)
                raise HTTPException(status_code=400, detail=safety.refusal_message)
            if getattr(settings, "guardrails_pii_masking", True) and safety.sanitized_text:
                request_obj = request_obj.model_copy(update={"query": safety.sanitized_text})

        query_start = time.perf_counter()
        # 0. Load conversation history with progressive summarization (§20)
        conversation_messages = ""
        conv_repo = ConversationRepository(db)

        if request_obj.conversation_id:
            try:
                conversation_messages = await _load_conversation_context(
                    conv_repo, request_obj.conversation_id, owner_key
                )
            except Exception as e:
                logger.warning("Failed to load conversation history: %s", e)
        else:
            # Auto-create a conversation if none provided
            try:
                from backend.api.conversations import generate_conversation_title
                conv = await conv_repo.create_conversation(
                    title=generate_conversation_title(request_obj.query), owner_key=owner_key
                )
                request_obj = request_obj.model_copy(
                    update={"conversation_id": conv.id}
                )
            except Exception as e:
                logger.warning("Failed to auto-create conversation: %s", e)

        # 1. Fetch document extensions and paths if document_ids are provided
        available_extensions = []
        file_paths = []
        image_file_paths = []
        structured_docs = []
        image_docs = []

        if request_obj.document_ids:
            doc_filters = [Document.id.in_(request_obj.document_ids)]
            if owner_key is not None:
                doc_filters.append(or_(Document.owner_key == owner_key, Document.owner_key.is_(None)))
            result = await db.execute(
                select(Document).where(*doc_filters)
            )
            docs = result.scalars().all()
            for doc in docs:
                ext = "." + doc.filename.split(".")[-1].lower() if "." in doc.filename else ""
                available_extensions.append(ext)
                if ext in [".csv", ".xlsx", ".xls"]:
                    file_paths.append(doc.file_path)
                    structured_docs.append(doc)
                if ext in [".png", ".jpg", ".jpeg"]:
                    image_file_paths.append(doc.file_path)
                    image_docs.append(doc)

        doc_id_strs = [str(d) for d in request_obj.document_ids] if request_obj.document_ids else None

        # ── Check Semantic Cache (Pre-Retrieval) ─────────────
        from backend.config import get_settings
        settings = get_settings()

        query_embedding = None
        if settings.semantic_cache_enabled:
            try:
                from backend.retrieval.semantic_cache import get_semantic_cache
                from backend.embeddings import get_embedding_provider

                cache = get_semantic_cache()
                emb_provider = get_embedding_provider()
                query_embedding = await emb_provider.embed_query(request_obj.query)
                cached_data = cache.get(
                    query_embedding=query_embedding,
                    document_ids=doc_id_strs,
                    owner_key=owner_key,
                    route=request_obj.force_route,
                )
                if cached_data:
                    cached_response = QueryResponse(**cached_data)
                    cached_response.conversation_id = request_obj.conversation_id
                    cached_response.query = request_obj.query
                    elapsed = time.perf_counter() - query_start
                    cached_response.retrieval_metadata["response_time_seconds"] = round(elapsed, 4)

                    # Guardrails: Output Sanitization on cached responses
                    if getattr(settings, "guardrails_enabled", True) and getattr(settings, "guardrails_secret_leak_check", True):
                        from backend.security.guardrails import get_guardrails
                        cached_response.answer = get_guardrails().sanitize_output(cached_response.answer).sanitized_text

                    # Persist conversation turns if conversation_id is active
                    if request_obj.conversation_id:
                        try:
                            await conv_repo.add_message(
                                conversation_id=request_obj.conversation_id,
                                role="user",
                                content=request_obj.query,
                                owner_key=owner_key,
                            )
                            citation_data = [
                                {
                                    "document_name": c.document_name,
                                    "content_snippet": c.content_snippet,
                                    "page_number": c.page_number,
                                }
                                for c in cached_response.citations
                            ]
                            await conv_repo.add_message(
                                conversation_id=request_obj.conversation_id,
                                role="assistant",
                                content=cached_response.answer,
                                citations=citation_data,
                                metadata=cached_response.retrieval_metadata,
                                owner_key=owner_key,
                            )
                        except Exception as conv_err:
                            logger.warning("Failed to save cached conversation turn: %s", conv_err)

                    logger.info(
                        "Served query from Semantic Cache in %.4fs | query='%s'",
                        elapsed,
                        request_obj.query[:60],
                    )
                    return cached_response
            except Exception as cache_err:
                logger.debug("Semantic cache lookup skipped: %s", cache_err)

        # 2. Intent Classification & Dynamic Model Routing
        from backend.routing.query_router import get_query_router, RouteType, ModelTier, RoutingDecision

        router_svc = get_query_router()
        decision: RoutingDecision = await router_svc.classify_intent(
            request_obj.query, available_extensions
        )
        route: RouteType = decision.route
        model_tier: ModelTier = decision.model_tier
        model_name: Optional[str] = decision.model_name

        # Priority 1: Per-request explicit override
        if request_obj.force_route:
            try:
                route = RouteType(request_obj.force_route.lower())
                logger.info("Per-request forced route: %s", route)
            except ValueError:
                logger.warning(
                    "Unknown forced route '%s', falling back to adaptive routing",
                    request_obj.force_route,
                )
        elif request_obj.use_agent is True:
            route = RouteType.AGENTIC
            model_tier = ModelTier.REASONING
            logger.info("Per-request forced agentic RAG via use_agent=True")
        elif request_obj.use_agent is False:
            route = RouteType.RAG
            model_tier = ModelTier.FAST
            logger.info("Per-request forced standard RAG via use_agent=False")

        # Priority 2: Global force override
        if getattr(settings, "agentic_rag_force", False):
            route = RouteType.AGENTIC
            model_tier = ModelTier.REASONING
            logger.info("Agentic RAG globally forced via settings.agentic_rag_force")

        # If router chose agentic, but agentic_rag_enabled is False, downgrade to RAG
        if route == RouteType.AGENTIC and not settings.agentic_rag_enabled:
            logger.info(
                "Agentic RAG disabled in settings — downgrading adaptive agentic route to standard RAG"
            )
            route = RouteType.RAG
            model_tier = ModelTier.FAST

        # 3. Execute based on route and model tier
        # Internal-secret-gated retrieval/verification overrides for architecture benchmarks
        retrieval_overrides, verification_override = _parse_benchmark_overrides(request, settings)

        # Resolve remote storage URIs (e.g. s3://) to local temp files for tools that need paths
        from contextlib import ExitStack
        from backend.storage import get_storage_backend
        storage = get_storage_backend()

        response: QueryResponse
        with ExitStack() as stack:
            local_file_paths = [stack.enter_context(storage.get_local_path(p)) for p in file_paths]
            local_image_paths = [stack.enter_context(storage.get_local_path(p)) for p in image_file_paths]

            if route == RouteType.CHITCHAT:
                response = await _handle_chitchat(request_obj, conversation_messages, model_name=model_name)

            elif route == RouteType.AGENTIC:
                response = await _handle_agentic(
                    request_obj, local_file_paths, settings, db, conversation_messages, owner_key,
                    image_file_paths=local_image_paths,
                )

            elif route == RouteType.STRUCTURED_DATA and local_file_paths:
                response = await _handle_structured_data(
                    request_obj, local_file_paths, source_docs=structured_docs
                )

            elif route == RouteType.VISUAL and local_image_paths:
                response = await _handle_visual(
                    request_obj, local_image_paths, conversation_messages, source_docs=image_docs
                )

            else:
                # Default: standard RAG pipeline with selected model tier
                response = await _handle_rag(
                    request_obj,
                    conversation_messages,
                    settings,
                    owner_key,
                    model_tier=model_tier.value,
                    model_name=model_name,
                    retrieval_overrides=retrieval_overrides,
                    verification_override=verification_override,
                )

        # Inject model tier & routing decision into retrieval metadata
        response.retrieval_metadata.setdefault("model_tier", model_tier.value)
        if decision.reasoning:
            response.retrieval_metadata.setdefault("routing_reasoning", decision.reasoning)

        # 4. Clean answer to ensure no programming/traceback errors are presented
        from backend.utils.error_sanitizer import clean_response_answer, sanitize_error_message
        response.answer = clean_response_answer(response.answer)

        # Guardrails: Output Sanitization (Secret leakage protection)
        if getattr(settings, "guardrails_enabled", True) and getattr(settings, "guardrails_secret_leak_check", True):
            from backend.security.guardrails import get_guardrails
            out_result = get_guardrails().sanitize_output(response.answer)
            response.answer = out_result.sanitized_text
            if out_result.has_leaks:
                logger.warning("Redacted %d secret(s) from response answer", len(out_result.redacted_secrets))

        # 5. Record timing
        query_elapsed = time.perf_counter() - query_start
        response.retrieval_metadata["response_time_seconds"] = round(query_elapsed, 3)
        usage = response.retrieval_metadata
        try:
            db.add(UsageEvent(
                owner_key=owner_key,
                provider=settings.llm_provider,
                model=usage.get("llm_model", settings.llm_model),
                route=usage.get("route"),
                input_tokens=usage.get("estimated_input_tokens", 0),
                output_tokens=usage.get("estimated_output_tokens", 0),
                total_tokens=usage.get("estimated_total_tokens", 0),
                estimated_cost_usd=usage.get("estimated_cost_usd", 0.0),
                usage_source=usage.get("usage_source"),
            ))
            await db.commit()
        except Exception as usage_error:
            await db.rollback()
            logger.warning("Failed to record usage event: %s", usage_error)
        logger.info(
            "Query completed in %.2fs | route=%s | query='%s'",
            query_elapsed,
            response.retrieval_metadata.get("route", "unknown"),
            request_obj.query[:80],
        )

        # 6. Save conversation messages (§20)
        if request_obj.conversation_id:
            try:
                # Save user message
                await conv_repo.add_message(
                    conversation_id=request_obj.conversation_id,
                    role="user",
                    content=request_obj.query,
                    owner_key=owner_key,
                )
                # Save assistant response
                citation_data = [
                    {
                        "document_name": c.document_name,
                        "content_snippet": c.content_snippet,
                        "page_number": c.page_number,
                    }
                    for c in response.citations
                ]
                await conv_repo.add_message(
                    conversation_id=request_obj.conversation_id,
                    role="assistant",
                    content=response.answer,
                    citations=citation_data,
                    metadata=response.retrieval_metadata,
                    owner_key=owner_key,
                )
            except Exception as e:
                logger.warning("Failed to save conversation messages: %s", e)

        # 7. Store in Semantic Cache for fast subsequent answers
        if settings.semantic_cache_enabled and response.answer and query_embedding is not None:
            try:
                from backend.retrieval.semantic_cache import get_semantic_cache

                cache = get_semantic_cache()
                cache.set(
                    query=request_obj.query,
                    query_embedding=query_embedding,
                    response_dict=response.model_dump(mode="json"),
                    document_ids=doc_id_strs,
                    owner_key=owner_key,
                    route=response.retrieval_metadata.get("route"),
                )
            except Exception as cache_save_err:
                logger.debug("Semantic cache store skipped: %s", cache_save_err)

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Query failed: %s", e, exc_info=True)
        err_str = str(e).lower()
        if type(e).__name__ == "ResourceExhausted" or any(kw in err_str for kw in ("429", "quota", "rate limit")):
            raise HTTPException(
                status_code=429,
                detail="The AI assistant is experiencing high demand or has exceeded its quota. Please try again later.",
            )
        
        from backend.utils.error_sanitizer import sanitize_error_message
        friendly_detail = sanitize_error_message(
            e,
            default_fallback="We encountered an unexpected issue while researching your question. Please try asking again or rephrasing your prompt.",
        )
        raise HTTPException(
            status_code=500,
            detail=friendly_detail,
        )

@router.post("/query/stream", include_in_schema=False)
@router.post("/query_stream")
@limiter.limit("10/minute")
async def query_stream(request_obj: QueryRequest, request: Request, response: Response, db: AsyncSession = Depends(get_db)):
    """
    Stream standard RAG answers, or execute the full routed pipeline when a
    route is explicitly selected by the client.
    """
    try:
        await enforce_question_access(request, response)
        owner_key = await get_user_key(request, response)
        from backend.api.usage import enforce_usage_limits
        await enforce_usage_limits(db, owner_key)

        from backend.config import get_settings
        settings = get_settings()

        # Guardrails: Input Safety & PII Masking
        if getattr(settings, "guardrails_enabled", True):
            from backend.security.guardrails import get_guardrails
            guard = get_guardrails()
            safety = guard.check_input(request_obj.query)
            if not safety.is_safe:
                logger.warning("Streaming query rejected by input guardrail: %s", safety.violations)
                raise HTTPException(status_code=400, detail=safety.refusal_message)
            if getattr(settings, "guardrails_pii_masking", True) and safety.sanitized_text:
                request_obj = request_obj.model_copy(update={"query": safety.sanitized_text})
        conversation_messages = ""
        conv_repo = ConversationRepository(db)

        if request_obj.conversation_id:
            try:
                conversation_messages = await _load_conversation_context(
                    conv_repo, request_obj.conversation_id, owner_key
                )
            except Exception as e:
                logger.warning("Failed to load conversation history: %s", e)
        else:
            try:
                from backend.api.conversations import generate_conversation_title
                conv = await conv_repo.create_conversation(
                    title=generate_conversation_title(request_obj.query), owner_key=owner_key
                )
                request_obj = request_obj.model_copy(
                    update={"conversation_id": conv.id}
                )
            except Exception as e:
                logger.warning("Failed to auto-create conversation: %s", e)

        from backend.generation.service import get_generation_service
        service = get_generation_service()

        async def stream_generator():
            try:
                import json
                from backend.security.guardrails import StreamingSecretFilter

                secret_filter = StreamingSecretFilter()

                streamed_answer = []
                streamed_citations = []
                streamed_metadata = {}
                if request_obj.conversation_id:
                    yield json.dumps({"conversation_id": str(request_obj.conversation_id)}) + "\n"

                # Specialized agentic/multimodal routes are handled via query(), standard RAG is streamed
                is_specialized_route = (
                    request_obj.use_agent is True
                    or (request_obj.force_route and request_obj.force_route.lower() in ("agentic", "structured_data", "visual"))
                )

                if is_specialized_route:
                    route_name = (request_obj.force_route or "agentic").replace("_", " ").title()
                    yield json.dumps({"chunk": f"> ⚙️ *Analyzing with {route_name}...*\n\n"}) + "\n"
                    routed_response = await query(request_obj, request, response, db)
                    for filtered in secret_filter.filter_chunk(json.dumps({
                        "citations": [citation.model_dump(mode="json") for citation in routed_response.citations],
                        "chunk": routed_response.answer,
                    }) + "\n"):
                        yield filtered
                    for flushed in secret_filter.flush_chunks():
                        yield flushed
                    return

                # Check Semantic Cache for standard streaming
                from backend.config import get_settings as _get_settings
                _settings = _get_settings()
                doc_id_strs = [str(d) for d in request_obj.document_ids] if request_obj.document_ids else None
                stream_embedding = None

                if _settings.semantic_cache_enabled:
                    try:
                        from backend.retrieval.semantic_cache import get_semantic_cache
                        from backend.embeddings import get_embedding_provider

                        cache = get_semantic_cache()
                        emb_provider = get_embedding_provider()
                        stream_embedding = await emb_provider.embed_query(request_obj.query)
                        cached = cache.get(
                            query_embedding=stream_embedding,
                            document_ids=doc_id_strs,
                            owner_key=owner_key,
                            route=request_obj.force_route,
                        )
                        if cached:
                            yield json.dumps({
                                "citations": cached.get("citations", []),
                                "metadata": cached.get("retrieval_metadata", {}),
                            }) + "\n"
                            for filtered in secret_filter.filter_chunk(json.dumps({"chunk": cached.get("answer", "")}) + "\n"):
                                yield filtered
                            for flushed in secret_filter.flush_chunks():
                                yield flushed

                            if request_obj.conversation_id:
                                try:
                                    await conv_repo.add_message(
                                        conversation_id=request_obj.conversation_id,
                                        role="user",
                                        content=request_obj.query,
                                        owner_key=owner_key,
                                    )
                                    await conv_repo.add_message(
                                        conversation_id=request_obj.conversation_id,
                                        role="assistant",
                                        content=cached.get("answer", ""),
                                        citations=cached.get("citations", []),
                                        metadata=cached.get("retrieval_metadata", {}),
                                        owner_key=owner_key,
                                    )
                                except Exception:
                                    pass
                            return
                    except Exception as cache_stream_err:
                        logger.debug("Semantic cache stream check skipped: %s", cache_stream_err)

                # Check Intent & Model Tiering for stream
                from backend.routing.query_router import get_query_router, RouteType, ModelTier
                router_svc = get_query_router()
                stream_decision = await router_svc.classify_intent(request_obj.query, available_extensions)

                if stream_decision.route == RouteType.CHITCHAT:
                    chitchat_res = await _handle_chitchat(request_obj, conversation_messages, model_name=stream_decision.model_name)
                    yield json.dumps({"citations": []}) + "\n"
                    for filtered in secret_filter.filter_chunk(json.dumps({"chunk": chitchat_res.answer}) + "\n"):
                        yield filtered
                    for flushed in secret_filter.flush_chunks():
                        yield flushed
                    yield json.dumps({"metadata": chitchat_res.retrieval_metadata}) + "\n"
                    if request_obj.conversation_id:
                        try:
                            await conv_repo.add_message(
                                conversation_id=request_obj.conversation_id,
                                role="user",
                                content=request_obj.query,
                                owner_key=owner_key,
                            )
                            await conv_repo.add_message(
                                conversation_id=request_obj.conversation_id,
                                role="assistant",
                                content=chitchat_res.answer,
                                citations=[],
                                metadata=chitchat_res.retrieval_metadata,
                                owner_key=owner_key,
                            )
                        except Exception:
                            pass
                    return

                async for chunk in service.answer_stream(
                    request_obj,
                    conversation_messages=conversation_messages,
                    owner_key=owner_key,
                    model_tier=stream_decision.model_tier.value,
                    model_name=stream_decision.model_name,
                ):
                    for filtered in secret_filter.filter_chunk(chunk):
                        yield filtered
                        try:
                            event = json.loads(filtered)
                            if event.get("chunk"):
                                streamed_answer.append(event["chunk"])
                            if event.get("citations"):
                                streamed_citations = event["citations"]
                            if event.get("metadata"):
                                streamed_metadata = event["metadata"]
                        except (TypeError, json.JSONDecodeError):
                            continue

                for flushed in secret_filter.flush_chunks():
                    yield flushed
                    try:
                        event = json.loads(flushed)
                        if event.get("chunk"):
                            streamed_answer.append(event["chunk"])
                    except (TypeError, json.JSONDecodeError):
                        pass

                try:
                    from backend.config import get_settings
                    usage = streamed_metadata
                    settings = get_settings()
                    db.add(UsageEvent(
                        owner_key=owner_key,
                        provider=settings.llm_provider,
                        model=usage.get("llm_model", settings.llm_model),
                        route="rag",
                        input_tokens=usage.get("estimated_input_tokens", 0),
                        output_tokens=usage.get("estimated_output_tokens", 0),
                        total_tokens=usage.get("estimated_total_tokens", 0),
                        estimated_cost_usd=usage.get("estimated_cost_usd", 0.0),
                        usage_source=usage.get("usage_source"),
                    ))
                    await db.commit()
                except Exception as usage_error:
                    await db.rollback()
                    logger.warning("Failed to record streaming usage event: %s", usage_error)

                if request_obj.conversation_id:
                    await conv_repo.add_message(
                        conversation_id=request_obj.conversation_id,
                        role="user",
                        content=request_obj.query,
                        owner_key=owner_key,
                    )
                    await conv_repo.add_message(
                        conversation_id=request_obj.conversation_id,
                        role="assistant",
                        content="".join(streamed_answer),
                        citations=streamed_citations,
                        metadata=streamed_metadata,
                        owner_key=owner_key,
                    )

                # Post-stream verification (Phase 7): append warnings without blocking the stream
                try:
                    from backend.config import get_settings as _get_settings
                    _settings = _get_settings()
                    if _settings.verification_enabled and streamed_citations and streamed_answer:
                        from backend.verification.service import get_verification_service
                        from backend.schemas.queries import Citation
                        verifier = get_verification_service()
                        citation_objs = [Citation(**c) for c in streamed_citations]
                        full_evidence = [c.get("content_snippet", "") for c in streamed_citations]
                        vr = await verifier.verify(
                            request_obj.query,
                            "".join(streamed_answer),
                            citation_objs,
                            full_evidence_texts=full_evidence,
                        )
                        if not vr.is_fully_supported or vr.contradictions:
                            # Send verification warnings as a final chunk
                            warnings = vr.revised_answer[len("".join(streamed_answer)):] if vr.revised_answer else ""
                            if warnings.strip():
                                for filtered in secret_filter.filter_chunk(json.dumps({"chunk": warnings}) + "\n"):
                                    yield filtered
                                for flushed in secret_filter.flush_chunks():
                                    yield flushed
                except Exception as ver_err:
                    logger.debug("Post-stream verification skipped: %s", ver_err)

                # Store streamed response in Semantic Cache
                if _settings.semantic_cache_enabled and stream_embedding is not None and streamed_answer:
                    try:
                        from backend.retrieval.semantic_cache import get_semantic_cache

                        cache = get_semantic_cache()
                        cache.set(
                            query=request_obj.query,
                            query_embedding=stream_embedding,
                            response_dict={
                                "answer": "".join(streamed_answer),
                                "query": request_obj.query,
                                "citations": streamed_citations,
                                "conversation_id": request_obj.conversation_id,
                                "retrieval_metadata": streamed_metadata or {"route": "rag"},
                            },
                            document_ids=doc_id_strs,
                            owner_key=owner_key,
                            route="rag",
                        )
                    except Exception as cache_save_err:
                        logger.debug("Semantic cache stream store skipped: %s", cache_save_err)
            except Exception as e:
                err_str = str(e).lower()
                if type(e).__name__ == "ResourceExhausted" or any(kw in err_str for kw in ("429", "quota", "rate limit")):
                    yield json.dumps({"error": "The AI assistant is experiencing high demand or has exceeded its quota. Please try again later."}) + "\n"
                    return
                
                from backend.utils.error_sanitizer import sanitize_error_message
                friendly_detail = sanitize_error_message(e, default_fallback="We encountered an unexpected issue while researching your question.")
                yield json.dumps({"error": friendly_detail}) + "\n"

        stream_response = StreamingResponse(stream_generator(), media_type="application/x-ndjson")
        for header in response.raw_headers:
            if header[0].lower() == b"set-cookie":
                stream_response.raw_headers.append(header)
        return stream_response

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Query stream failed: %s", e, exc_info=True)
        err_str = str(e).lower()
        if type(e).__name__ == "ResourceExhausted" or any(kw in err_str for kw in ("429", "quota", "rate limit")):
            raise HTTPException(
                status_code=429,
                detail="The AI assistant is experiencing high demand or has exceeded its quota. Please try again later.",
            )
        from backend.utils.error_sanitizer import sanitize_error_message
        friendly_detail = sanitize_error_message(e, default_fallback="We encountered an unexpected issue.")
        raise HTTPException(status_code=500, detail=friendly_detail)


# ── Semantic Cache Management ───────────────────────────────

@router.get("/cache/stats", tags=["Cache"])
async def get_cache_stats():
    """Retrieve Semantic Cache metrics, total entries, and hit rates."""
    from backend.retrieval.semantic_cache import get_semantic_cache
    return get_semantic_cache().stats()


@router.post("/cache/clear", tags=["Cache"])
async def clear_cache():
    """Clear all cached queries from the Semantic Cache."""
    from backend.retrieval.semantic_cache import get_semantic_cache
    get_semantic_cache().clear()
    return {"status": "cleared", "message": "Semantic cache flushed successfully"}


# ── Guardrails Audit Management ─────────────────────────────

@router.get("/guardrails/stats", tags=["Guardrails"])
async def get_guardrails_stats():
    """Retrieve security audit metrics, injection blocks, PII masking, and redacted secrets."""
    from backend.security.guardrails import get_guardrails
    return get_guardrails().get_stats()


# ── Route Handlers ──────────────────────────────────────────


async def _handle_agentic(
    request: QueryRequest,
    file_paths: list,
    settings,
    db: AsyncSession,
    conversation_messages: list = None,
    owner_key: str = None,
    image_file_paths: list = None,
) -> QueryResponse:
    """Handle agentic RAG with decomposition and self-correction (Phase 6)."""
    logger.info("Executing via LangGraph Agentic RAG Orchestrator")
    from backend.agent.orchestrator import AgentOrchestrator

    orchestrator = AgentOrchestrator()
    state = await orchestrator.run(
        query=request.query,
        document_ids=request.document_ids,
        structured_file_paths=file_paths,
        image_file_paths=image_file_paths,
        conversation_messages=conversation_messages,
        owner_key=owner_key,
    )

    # Deduplicate citations
    unique_citations = {c["chunk_id"]: c for c in state.citations}.values()

    from backend.schemas.queries import Citation

    final_citations = []
    for c in unique_citations:
        final_citations.append(Citation(**c))

    final_answer = state.final_answer or "No answer generated."

    # Phase 7: Reliability & Verification (with full evidence, not truncated snippets)
    if settings.verification_enabled:
        from backend.verification.service import get_verification_service

        verifier = get_verification_service()
        # Pass full evidence from agent steps for proper fact-checking (Task 1.4)
        full_evidence_texts = [step.observation for step in state.steps]
        verification_result = await verifier.verify(
            request.query,
            final_answer,
            final_citations,
            full_evidence_texts=full_evidence_texts,
        )
        final_answer = verification_result.revised_answer or final_answer

    from backend.evaluation.evaluator import estimate_cost

    model_used = settings.llm_reasoning_model or settings.llm_model
    agent_cost = estimate_cost(state.input_tokens, state.output_tokens, model_name=model_used)

    return QueryResponse(
        answer=final_answer,
        query=request.query,
        citations=final_citations,
        conversation_id=request.conversation_id,
        retrieval_metadata={
            "route": "agentic",
            "steps": len(state.steps),
            "sub_questions": len(state.sub_questions),
            "overall_confidence": state.overall_confidence,
            "llm_model": model_used,
            "estimated_input_tokens": state.input_tokens,
            "estimated_output_tokens": state.output_tokens,
            "estimated_total_tokens": state.input_tokens + state.output_tokens,
            "estimated_cost_usd": agent_cost,
            "usage_source": "agent_estimate",
        },
    )


async def _handle_structured_data(
    request: QueryRequest,
    file_paths: list,
    source_docs: Optional[list] = None,
) -> QueryResponse:
    """Handle structured data queries via Pandas Agent (Phase 4)."""
    logger.info("Executing via Pandas Agent for %d files", len(file_paths))
    from backend.schemas.queries import Citation

    agent = PandasAgent()
    answer = await agent.run(request.query, file_paths)

    citations = [
        Citation(
            document_id=doc.id,
            document_name=doc.filename,
            chunk_id=doc.id,
            page_number=None,
            section="tabular_data",
            content_snippet=f"Structured data analysis performed on {doc.filename}",
            relevance_score=1.0,
        )
        for doc in (source_docs or [])
    ]

    return QueryResponse(
        answer=answer,
        query=request.query,
        citations=citations,
        conversation_id=request.conversation_id,
        retrieval_metadata={
            "route": "structured_data",
            "files_analyzed": len(file_paths),
        },
    )


async def _handle_visual(
    request: QueryRequest,
    image_file_paths: list,
    conversation_messages: list,
    source_docs: Optional[list] = None,
) -> QueryResponse:
    """Handle visual queries using VLM (Phase 3 — new route)."""
    logger.info("Executing via Visual/VLM pipeline for %d images", len(image_file_paths))
    from backend.schemas.queries import Citation

    from backend.processing.vlm import get_vlm
    from PIL import Image

    vlm = get_vlm()
    results = []

    for img_path in image_file_paths[:3]:  # Cap at 3 images to control cost
        try:
            image = Image.open(img_path)
            description = await vlm.analyze_image(
                image,
                prompt=f"Answer this question about the image: {request.query}",
            )
            if description:
                import os
                results.append(f"[Image: {os.path.basename(img_path)}]\n{description}")
        except Exception as e:
            logger.warning("VLM analysis failed for %s: %s", img_path, e)

    if results:
        # Combine VLM results with standard RAG if available
        vlm_context = "\n\n".join(results)
        from backend.generation.llm import get_llm

        llm = get_llm()
        answer = await llm.generate(
            [
                {
                    "role": "system",
                    "content": (
                        "You are an Advanced Visual Analysis Assistant known for providing "
                        "**thorough, in-depth, and comprehensive** answers based on image analysis.\n\n"
                        "Rules:\n"
                        "- Provide detailed, expert-level interpretations of visual content.\n"
                        "- Use rich formatting: headings, bullet points, tables, and callouts.\n"
                        "- If the visual analysis provides quantitative data (charts, graphs), "
                        "extract and present the key numbers, trends, and patterns.\n"
                        "- If the visual analysis is insufficient, clearly state what is missing "
                        "and suggest what additional images or context would help.\n"
                        "- Distinguish between what you can directly observe and any inferences you make.\n"
                        "- Structure your answer: direct observation first, then analysis, then key takeaways."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {request.query}\n\n"
                        f"Visual Analysis Results:\n{vlm_context}"
                    ),
                },
            ],
            temperature=0.3,
        )
    else:
        answer = (
            "I couldn't analyze the visual content. "
            "Please ensure image files are uploaded and accessible."
        )

    visual_citations = [
        Citation(
            document_id=doc.id,
            document_name=doc.filename,
            chunk_id=doc.id,
            page_number=1,
            section="visual_analysis",
            content_snippet=f"Visual/VLM analysis performed on {doc.filename}",
            relevance_score=1.0,
        )
        for doc in (source_docs or [])[:3]
    ] if results else []

    return QueryResponse(
        answer=answer,
        query=request.query,
        citations=visual_citations,
        conversation_id=request.conversation_id,
        retrieval_metadata={
            "route": "visual",
            "images_analyzed": len(results),
        },
    )


async def _handle_chitchat(
    request: QueryRequest,
    conversation_messages: list | str = None,
    model_name: str = None,
) -> QueryResponse:
    """Handle conversational chitchat / greetings without expensive document retrieval."""
    logger.info("Executing conversational chitchat fast-path")
    from backend.generation.llm import get_llm
    from backend.generation.prompt_templates import format_conversation_history

    llm = get_llm(model_name=model_name, tier="fast")
    conv_history = format_conversation_history(conversation_messages) if conversation_messages else ""

    messages = [
        {
            "role": "system",
            "content": (
                "You are an intelligent, friendly AI assistant for an enterprise Multimodal & Agentic RAG system. "
                "Respond cordially and concisely to the user's greeting or question. "
                "Briefly let them know they can ask questions about their uploaded documents (PDFs, images, CSVs), "
                "perform calculations, or request deep cross-document analysis."
            ),
        },
    ]
    if conv_history:
        messages.append({"role": "user", "content": conv_history})
    messages.append({"role": "user", "content": request.query})

    gen_start = time.perf_counter()
    answer = await llm.generate(messages, temperature=0.5, max_tokens=256)
    gen_time = time.perf_counter() - gen_start

    from backend.generation.service import _usage_metadata

    usage_meta = _usage_metadata(llm, messages, answer)

    return QueryResponse(
        answer=answer,
        query=request.query,
        citations=[],
        conversation_id=request.conversation_id,
        retrieval_metadata={
            "route": "chitchat",
            "model_tier": "fast",
            "llm_model": llm.model_name,
            "chunks_retrieved": 0,
            "generation_time_seconds": round(gen_time, 3),
            **usage_meta,
        },
    )


async def _handle_rag(
    request: QueryRequest,
    conversation_messages: list,
    settings,
    owner_key: str = None,
    model_tier: str = None,
    model_name: str = None,
    retrieval_overrides: Optional[dict] = None,
    verification_override: Optional[bool] = None,
) -> QueryResponse:
    """Handle standard RAG pipeline (Phase 1-2) with dynamic model tiering."""
    logger.info("Executing via standard RAG pipeline (tier=%s, model=%s)", model_tier, model_name)
    from backend.generation.service import get_generation_service
    from backend.verification.service import get_verification_service

    service = get_generation_service()
    response = await service.answer(
        request,
        conversation_messages=conversation_messages,
        owner_key=owner_key,
        model_tier=model_tier,
        model_name=model_name,
        retrieval_overrides=retrieval_overrides,
    )
    response.retrieval_metadata["route"] = "rag"
    if model_tier:
        response.retrieval_metadata["model_tier"] = str(model_tier)
    if retrieval_overrides:
        response.retrieval_metadata["retrieval_overrides"] = dict(retrieval_overrides)

    # Phase 7: Reliability & Verification (with full evidence, only when citations exist)
    verify_enabled = settings.verification_enabled if verification_override is None else verification_override
    if verify_enabled and response.citations:
        verification_started = time.perf_counter()
        verifier = get_verification_service()
        # Pass full chunk content for reliable fact-checking (matches agentic handler)
        full_evidence = [
            c.content_snippet for c in response.citations
        ]
        verification_result = await verifier.verify(
            request.query, response.answer, response.citations,
            full_evidence_texts=full_evidence,
        )
        response.answer = verification_result.revised_answer or response.answer
        response.retrieval_metadata["verification_time_seconds"] = round(
            time.perf_counter() - verification_started, 3
        )
        response.retrieval_metadata["verification_status"] = (
            "revised" if verification_result.revised_answer else "passed"
        )
    else:
        response.retrieval_metadata["verification_status"] = "skipped" if not response.citations else "disabled"

    return response
