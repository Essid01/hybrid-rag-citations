# Evaluation report

| setting | value |
|---|---|
| date | 2026-12-29T14:41:09+00:00 |
| questions | 58 |
| questions_sha256 | 89d139012029 |
| corpus_commit | 3c09ba28f630 |
| embedding_model | BAAI/bge-small-en-v1.5 |
| reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| weights_dense_bm25 | 0.7/0.3 |
| llm_model | n/a |
| judge_model | n/a |

## Retrieval

| chunking | retrieval | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|---|
| fixed | dense | 0.395 | 0.496 | 0.587 | 0.649 | 0.594 |
| fixed | bm25 | 0.257 | 0.438 | 0.514 | 0.616 | 0.440 |
| fixed | hybrid | 0.373 | 0.504 | 0.609 | 0.649 | 0.563 |
| fixed | hybrid + rerank | 0.322 | 0.475 | 0.547 | 0.768 | 0.565 |
| recursive | dense | 0.279 | 0.453 | 0.518 | 0.670 | 0.465 |
| recursive | bm25 | 0.207 | 0.362 | 0.482 | 0.558 | 0.357 |
| recursive | hybrid | 0.290 | 0.486 | 0.562 | 0.670 | 0.484 |
| recursive | hybrid + rerank | 0.228 | 0.431 | 0.565 | 0.670 | 0.448 |
| semantic | dense | 0.304 | 0.453 | 0.634 | 0.717 | 0.499 |
| semantic | bm25 | 0.225 | 0.428 | 0.565 | 0.587 | 0.435 |
| semantic | hybrid | 0.326 | 0.547 | 0.612 | 0.717 | 0.535 |
| semantic | hybrid + rerank | 0.304 | 0.518 | 0.620 | 0.732 | 0.512 |

## Abstention threshold

Tuned on the same questions it is measured on, so treat it as optimistic.

| current_threshold | suggested_threshold | balanced_accuracy |
|---|---|---|
| 0.050 | 0.122 | 0.790 |

## Failures

- Retrieval, fixed: passage missing from the top 5 for simple-02, multi-hop-01, multi-hop-02, multi-hop-03, ambiguous-01, simple-05, simple-13, simple-17, simple-20, simple-21, simple-23, simple-24, multi-hop-05, multi-hop-06, multi-hop-07, multi-hop-08, multi-hop-09, multi-hop-10, multi-hop-11, multi-hop-12, multi-hop-13, multi-hop-14, ambiguous-02, ambiguous-03, ambiguous-04, ambiguous-05, ambiguous-06, ambiguous-07, ambiguous-08.
- Retrieval, recursive: passage missing from the top 5 for simple-02, multi-hop-01, multi-hop-02, multi-hop-03, ambiguous-01, simple-05, simple-09, simple-13, simple-20, simple-21, simple-23, multi-hop-05, multi-hop-07, multi-hop-09, multi-hop-10, multi-hop-11, multi-hop-13, multi-hop-14, ambiguous-02, ambiguous-03, ambiguous-04, ambiguous-05, ambiguous-06, ambiguous-07, ambiguous-08.
- Retrieval, semantic: passage missing from the top 5 for simple-02, multi-hop-01, multi-hop-02, multi-hop-03, ambiguous-01, simple-05, simple-13, simple-21, simple-23, multi-hop-05, multi-hop-07, multi-hop-09, multi-hop-10, multi-hop-11, multi-hop-13, multi-hop-14, ambiguous-02, ambiguous-03, ambiguous-04, ambiguous-05, ambiguous-06, ambiguous-07, ambiguous-08.
