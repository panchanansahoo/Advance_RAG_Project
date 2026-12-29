"""Differentiated multi-configuration retrieval benchmark across all queries in benchmark_dataset.json.

Evaluates 4 truly distinct retrieval pipelines directly against Pinecone + BM25 + Cross-Encoder:
  1. Vector Only (Vanilla RAG retrieval)
  2. BM25 Only (Keyword retrieval)
  3. Hybrid RRF (Vector + BM25 with Reciprocal Rank Fusion)
  4. Hybrid + Reranker (RRF + Cross-Encoder ms-marco-MiniLM-L-6-v2)

Reports BOTH document-level and page-level Recall@5, Precision@5, MRR, NDCG@5,
plus Avg and P95 retrieval latency (ms).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

from backend.config import get_settings
from backend.evaluation.evaluator import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from backend.retrieval.bm25_search import get_bm25_index
from backend.retrieval.service import RetrievalService


def _page_metrics(
    retrieved_pages: List[str], expected_pages: List[str], k: int = 5
) -> Dict[str, float]:
    return {
        "page_recall_at_5": recall_at_k(retrieved_pages, expected_pages, k=k),
        "page_precision_at_5": precision_at_k(retrieved_pages, expected_pages, k=k),
        "page_mrr": mean_reciprocal_rank(retrieved_pages, expected_pages),
        "page_ndcg_at_5": ndcg_at_k(retrieved_pages, expected_pages, k=k),
    }


async def run_benchmark(dataset_path: str, out_json: str, out_md: str) -> Dict:
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    settings = get_settings()

    bm25 = get_bm25_index()
    if not bm25.is_built:
        bm25.load_from_disk()
    if bm25.size < 50:
        from scripts.reindex_from_sqlite import load_unique_chunks
        from backend.retrieval.bm25_search import BM25Index

        payloads = load_unique_chunks(Path("advanced_rag.db"), clear_owner_key=True)
        fresh = BM25Index(persist_path="bm25_index.json")
        fresh.add_chunks(payloads)
        bm25.load_from_disk()
        print(f"Rebuilt BM25 index from advanced_rag.db: {bm25.size} chunks")
    print(f"Loaded BM25 index: {bm25.size} chunks | Dataset: {len(dataset)} queries")

    service = RetrievalService()

    configs = [
        {
            "name": "Vector Only (Vanilla)",
            "retrieval_strategy": "vector",
            "reranker_enabled": False,
            "query_rewriting_enabled": False,
            "context_compression_enabled": False,
        },
        {
            "name": "BM25 Only (Keyword)",
            "retrieval_strategy": "bm25",
            "reranker_enabled": False,
            "query_rewriting_enabled": False,
            "context_compression_enabled": False,
        },
        {
            "name": "Hybrid RRF (Vector + BM25)",
            "retrieval_strategy": "hybrid",
            "reranker_enabled": False,
            "query_rewriting_enabled": False,
            "context_compression_enabled": False,
        },
        {
            "name": "Hybrid + Reranker",
            "retrieval_strategy": "hybrid",
            "reranker_enabled": True,
            "query_rewriting_enabled": False,
            "context_compression_enabled": False,
        },
    ]

    # Warm up embedding + reranker once before timing
    await service.retrieve_chunks(
        query="warmup gradient descent",
        top_k=5,
        retrieval_strategy="hybrid",
        reranker_enabled=True,
        query_rewriting_enabled=False,
        context_compression_enabled=False,
    )

    results = []
    for cfg in configs:
        print(f"\nRunning: {cfg['name']} ({len(dataset)} queries)...")
        latencies: List[float] = []
        doc_r5, doc_p5, doc_mrr, doc_ndcg = [], [], [], []
        pg_r5, pg_p5, pg_mrr, pg_ndcg = [], [], [], []
        ctx_hit = []
        unique_top1: Set[str] = set()

        for item in dataset:
            q = item["question"]
            expected_sources = item.get("expected_sources", [])
            expected_pages = [f"{doc}::p{pg}" for doc, pg in item.get("expected_pages", [])]
            expected_ctxs = [c.lower() for c in item.get("expected_contexts", [])]

            t0 = time.perf_counter()
            chunks = await service.retrieve_chunks(
                query=q,
                top_k=5,
                retrieval_strategy=cfg["retrieval_strategy"],
                reranker_enabled=cfg["reranker_enabled"],
                query_rewriting_enabled=cfg["query_rewriting_enabled"],
                context_compression_enabled=cfg["context_compression_enabled"],
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms)

            top5 = chunks[:5]
            retrieved_docs = [c.source_filename or "" for c in top5]
            retrieved_pages = [f"{c.source_filename or ''}::p{c.page_number}" for c in top5]
            if top5:
                unique_top1.add(str(top5[0].chunk_id))

            if expected_sources:
                doc_r5.append(recall_at_k(retrieved_docs, expected_sources, k=5))
                doc_p5.append(precision_at_k(retrieved_docs, expected_sources, k=5))
                doc_mrr.append(mean_reciprocal_rank(retrieved_docs, expected_sources))
                doc_ndcg.append(ndcg_at_k(retrieved_docs, expected_sources, k=5))

            if expected_pages:
                pm = _page_metrics(retrieved_pages, expected_pages, k=5)
                pg_r5.append(pm["page_recall_at_5"])
                pg_p5.append(pm["page_precision_at_5"])
                pg_mrr.append(pm["page_mrr"])
                pg_ndcg.append(pm["page_ndcg_at_5"])

            if expected_ctxs:
                joined = " ".join(c.content.lower() for c in top5)
                ctx_hit.append(1.0 if any(ec in joined for ec in expected_ctxs) else 0.0)

        lat_sorted = sorted(latencies)
        p95_idx = min(int(len(lat_sorted) * 0.95), len(lat_sorted) - 1)
        row = {
            "configuration": cfg["name"],
            "queries": len(dataset),
            "doc_recall_at_5": round(sum(doc_r5) / max(len(doc_r5), 1), 4),
            "doc_precision_at_5": round(sum(doc_p5) / max(len(doc_p5), 1), 4),
            "doc_mrr": round(sum(doc_mrr) / max(len(doc_mrr), 1), 4),
            "doc_ndcg_at_5": round(sum(doc_ndcg) / max(len(doc_ndcg), 1), 4),
            "page_recall_at_5": round(sum(pg_r5) / max(len(pg_r5), 1), 4),
            "page_precision_at_5": round(sum(pg_p5) / max(len(pg_p5), 1), 4),
            "page_mrr": round(sum(pg_mrr) / max(len(pg_mrr), 1), 4),
            "page_ndcg_at_5": round(sum(pg_ndcg) / max(len(pg_ndcg), 1), 4),
            "context_hit_at_5": round(sum(ctx_hit) / max(len(ctx_hit), 1), 4),
            "avg_retrieval_ms": round(sum(latencies) / max(len(latencies), 1), 1),
            "p95_retrieval_ms": round(lat_sorted[p95_idx], 1),
            "unique_top1_chunks": len(unique_top1),
        }
        results.append(row)
        print(
            f"  Doc R@5={row['doc_recall_at_5']:.3f} MRR={row['doc_mrr']:.3f} NDCG@5={row['doc_ndcg_at_5']:.3f} | "
            f"Page R@5={row['page_recall_at_5']:.3f} MRR={row['page_mrr']:.3f} NDCG@5={row['page_ndcg_at_5']:.3f} | "
            f"CtxHit@5={row['context_hit_at_5']:.3f} | Avg={row['avg_retrieval_ms']:.1f}ms P95={row['p95_retrieval_ms']:.1f}ms"
        )

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_queries": len(dataset),
        "vector_store": settings.vector_db_provider,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "bm25_chunks": bm25.size,
        "results": results,
    }
    Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Differentiated Retrieval Benchmark Report",
        f"*Generated: {payload['timestamp']} | Dataset: {len(dataset)} verified queries | Total runs: {len(dataset) * len(configs)}*",
        "",
        f"**Setup:** Pinecone (`{settings.embedding_model}`, 768-dim) + BM25 (`{bm25.size}` chunks) + Cross-Encoder (`{settings.reranker_model}`)",
        "",
        "## Page-Level & Context Retrieval Metrics (strictest signal)",
        "",
        "| Configuration | Page R@5 | Page P@5 | Page MRR | Page NDCG@5 | Context Hit@5 | Avg (ms) | P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| **{r['configuration']}** | {r['page_recall_at_5']:.3f} | {r['page_precision_at_5']:.3f} | "
            f"{r['page_mrr']:.3f} | {r['page_ndcg_at_5']:.3f} | {r['context_hit_at_5']:.3f} | "
            f"{r['avg_retrieval_ms']:.1f} | {r['p95_retrieval_ms']:.1f} |"
        )
    lines.extend([
        "",
        "## Document-Level Retrieval Metrics",
        "",
        "| Configuration | Doc R@5 | Doc P@5 | Doc MRR | Doc NDCG@5 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for r in results:
        lines.append(
            f"| **{r['configuration']}** | {r['doc_recall_at_5']:.3f} | {r['doc_precision_at_5']:.3f} | "
            f"{r['doc_mrr']:.3f} | {r['doc_ndcg_at_5']:.3f} |"
        )

    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {out_json} and {out_md}")
    return payload


if __name__ == "__main__":
    asyncio.run(
        run_benchmark(
            "backend/evaluation/benchmark_dataset.json",
            "backend/evaluation/retrieval_benchmark.json",
            "backend/evaluation/retrieval_benchmark.md",
        )
    )
