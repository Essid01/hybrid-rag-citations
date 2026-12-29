# Project status

## Done
- Ingestion of a pinned FastAPI corpus (123 pages); markdown, text, HTML and PDF loaders.
- Three chunking strategies, synchronised Qdrant and BM25 indexes, deduplication.
- Hybrid retrieval with reranking, grounded answers, citation verification, confidence score,
  refusal path, prompt-injection delimiting.
- Retrieval evaluation on 58 questions (`eval/results/`).
- API, Streamlit interface, Docker Compose stack, CI.

| Strategy | Chunks | Near-duplicates removed |
|---|---|---|
| fixed | 930 | 35 |
| recursive | 1261 | 138 |
| semantic | 931 | 90 |

## Decisions
- Passages are annotated by character span; one index per chunking strategy.
- Structured outputs through `instructor.Mode.JSON_SCHEMA`, no forced tool choice, no `temperature`.
- At 0.95, deduplication removes some passages that differ in substance. Dropped passages are
  credited only when identical; 0.99 is worth comparing.

## Open
- Answer-level evaluation (billed model calls).
- Abstention threshold calibration on a held-out set.
