# Evaluation report

| setting | value |
|---|---|
| date | 2026-12-29T15:09:02+00:00 |
| questions | 58 |
| questions_sha256 | 9ff6ad9ffab4 |
| corpus_commit | 3c09ba28f630 |
| embedding_model | BAAI/bge-small-en-v1.5 |
| reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| weights_dense_bm25 | 0.7/0.3 |
| llm_model | n/a |
| judge_model | n/a |

## Retrieval

| chunking | retrieval | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|---|
| fixed | dense | 0.431 | 0.514 | 0.572 | 0.699 | 0.585 |
| fixed | bm25 | 0.257 | 0.449 | 0.504 | 0.652 | 0.443 |
| fixed | hybrid | 0.428 | 0.543 | 0.605 | 0.699 | 0.612 |
| fixed | hybrid + rerank | 0.348 | 0.489 | 0.547 | 0.775 | 0.579 |
| recursive | dense | 0.388 | 0.453 | 0.551 | 0.652 | 0.531 |
| recursive | bm25 | 0.268 | 0.388 | 0.504 | 0.558 | 0.414 |
| recursive | hybrid | 0.377 | 0.464 | 0.551 | 0.652 | 0.538 |
| recursive | hybrid + rerank | 0.304 | 0.442 | 0.536 | 0.652 | 0.499 |
| semantic | dense | 0.359 | 0.496 | 0.591 | 0.703 | 0.541 |
| semantic | bm25 | 0.246 | 0.471 | 0.565 | 0.620 | 0.462 |
| semantic | hybrid | 0.359 | 0.518 | 0.623 | 0.703 | 0.548 |
| semantic | hybrid + rerank | 0.377 | 0.496 | 0.620 | 0.775 | 0.594 |

## Abstention threshold

Tuned on the same questions it is measured on, so treat it as optimistic.

| current_threshold | suggested_threshold | balanced_accuracy |
|---|---|---|
| 0.050 | 0.347 | 0.775 |

## Failures

- Retrieval, fixed: passage missing from the top 5 for simple-02, multi-hop-01, multi-hop-02, multi-hop-03, ambiguous-01, simple-05, simple-13, simple-17, simple-18, simple-20, simple-21, simple-23, simple-24, multi-hop-04, multi-hop-05, multi-hop-06, multi-hop-07, multi-hop-08, multi-hop-09, multi-hop-10, multi-hop-11, multi-hop-12, multi-hop-13, multi-hop-14, ambiguous-03, ambiguous-05, ambiguous-06, ambiguous-07, ambiguous-08.
- Retrieval, recursive: passage missing from the top 5 for simple-02, multi-hop-01, multi-hop-02, multi-hop-03, ambiguous-01, simple-05, simple-13, simple-15, simple-17, simple-20, simple-21, multi-hop-04, multi-hop-05, multi-hop-06, multi-hop-07, multi-hop-08, multi-hop-09, multi-hop-10, multi-hop-11, multi-hop-12, multi-hop-13, multi-hop-14, ambiguous-02, ambiguous-03, ambiguous-05, ambiguous-06, ambiguous-07, ambiguous-08.
- Retrieval, semantic: passage missing from the top 5 for simple-02, multi-hop-01, multi-hop-02, multi-hop-03, ambiguous-01, simple-05, simple-13, simple-18, simple-20, simple-21, multi-hop-05, multi-hop-06, multi-hop-07, multi-hop-09, multi-hop-10, multi-hop-11, multi-hop-13, multi-hop-14, ambiguous-02, ambiguous-03, ambiguous-04, ambiguous-05, ambiguous-06, ambiguous-07, ambiguous-08.
