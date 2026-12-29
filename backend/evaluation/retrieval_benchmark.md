# Differentiated Retrieval Benchmark Report
*Generated: 2026-12-29T18:33:00.182871+00:00 | Dataset: 36 verified queries | Total runs: 144*

**Setup:** Pinecone (`all-mpnet-base-v2`, 768-dim) + BM25 (`295` chunks) + Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)

## Page-Level & Context Retrieval Metrics (strictest signal)

| Configuration | Page R@5 | Page P@5 | Page MRR | Page NDCG@5 | Context Hit@5 | Avg (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vector Only (Vanilla)** | 0.944 | 0.417 | 0.786 | 0.825 | 0.861 | 330.5 | 429.6 |
| **BM25 Only (Keyword)** | 0.764 | 0.378 | 0.736 | 0.732 | 0.889 | 0.9 | 2.0 |
| **Hybrid RRF (Vector + BM25)** | 0.889 | 0.417 | 0.765 | 0.800 | 0.861 | 334.0 | 384.2 |
| **Hybrid + Reranker** | 0.889 | 0.372 | 0.836 | 0.834 | 0.944 | 940.5 | 1412.9 |

## Document-Level Retrieval Metrics

| Configuration | Doc R@5 | Doc P@5 | Doc MRR | Doc NDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| **Vector Only (Vanilla)** | 0.972 | 0.917 | 0.938 | 0.952 |
| **BM25 Only (Keyword)** | 1.000 | 0.906 | 1.000 | 1.000 |
| **Hybrid RRF (Vector + BM25)** | 0.972 | 0.944 | 0.958 | 0.962 |
| **Hybrid + Reranker** | 1.000 | 0.939 | 1.000 | 1.000 |
