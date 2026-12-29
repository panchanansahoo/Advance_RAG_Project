"""Rebuild bm25_index.json and Pinecone (or configured vector store) from advanced_rag.db."""

from __future__ import annotations

import argparse
import asyncio
import sqlite3
from pathlib import Path
from typing import Dict, List

from backend.config import get_settings
from backend.embeddings import get_embedding_provider
from backend.retrieval.bm25_search import BM25Index
from backend.retrieval.vector_store import get_vector_store


def load_unique_chunks(db_path: Path, clear_owner_key: bool = False) -> List[Dict]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        # Pick the first COMPLETED document record per filename to skip duplicate uploads
        docs = con.execute(
            """
            SELECT id, filename, owner_key
            FROM documents
            WHERE status = 'COMPLETED'
            ORDER BY created_at ASC
            """
        ).fetchall()
        seen_filenames = set()
        selected_docs = {}
        for row in docs:
            if row["filename"] in seen_filenames:
                continue
            seen_filenames.add(row["filename"])
            selected_docs[row["id"]] = (row["filename"], None if clear_owner_key else row["owner_key"])

        payloads: List[Dict] = []
        for doc_id, (filename, owner_key) in selected_docs.items():
            rows = con.execute(
                """
                SELECT id, chunk_index, content, content_type, page_number, section
                FROM chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()
            for r in rows:
                payload = {
                    "chunk_id": str(r["id"]),
                    "document_id": str(doc_id),
                    "content": r["content"],
                    "content_type": str(r["content_type"] or "text").lower(),
                    "page_number": r["page_number"],
                    "section": r["section"],
                    "source_filename": filename,
                    "chunk_index": r["chunk_index"],
                }
                if owner_key:
                    payload["owner_key"] = owner_key
                payloads.append(payload)
        return payloads
    finally:
        con.close()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="advanced_rag.db")
    parser.add_argument("--bm25-path", default="bm25_index.json")
    parser.add_argument("--clear-owner-key", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    settings = get_settings()
    payloads = load_unique_chunks(Path(args.db), clear_owner_key=args.clear_owner_key)
    files = sorted({p["source_filename"] for p in payloads})
    print(f"Loaded {len(payloads)} unique chunks from {len(files)} documents: {files}")

    # 1. Rebuild BM25 index cleanly from scratch
    bm25_index = BM25Index(persist_path=args.bm25_path)
    bm25_index.add_chunks(payloads)
    print(f"Rebuilt BM25 index at {args.bm25_path} ({bm25_index.size} chunks)")

    # 2. Embed and upsert into configured vector store (Pinecone / ChromaDB / Qdrant)
    emb_provider = get_embedding_provider()
    vector_store = get_vector_store()
    await vector_store.initialize(settings.qdrant_collection, emb_provider.dimension)

    ids = [p["chunk_id"] for p in payloads]
    texts = [p["content"] for p in payloads]
    for i in range(0, len(payloads), args.batch_size):
        batch_ids = ids[i : i + args.batch_size]
        batch_texts = texts[i : i + args.batch_size]
        batch_payloads = payloads[i : i + args.batch_size]
        embeddings = await emb_provider.embed(batch_texts)
        await vector_store.add(ids=batch_ids, embeddings=embeddings, payloads=batch_payloads)
        print(f"Upserted {min(i + args.batch_size, len(payloads))}/{len(payloads)} vectors")

    total = await vector_store.count()
    print(f"Done! Vector store ({settings.vector_db_provider}) count: {total}")


if __name__ == "__main__":
    asyncio.run(main())
