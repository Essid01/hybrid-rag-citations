# Hybrid RAG with verified citations

Question answering over the FastAPI documentation: dense and BM25 retrieval, weighted rank
fusion, cross-encoder reranking, answers with inline citations that a judge model checks
against their sources, and a structured "I don't know".

## Results

Retrieval on 58 questions over 123 pages (46 have an answer, 12 deliberately do not). A question
with several source passages scores fully only when all of them are retrieved.

| Chunking | Retrieval | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| fixed | dense | 0.431 | 0.572 | 0.699 | 0.585 |
| fixed | hybrid | 0.428 | 0.605 | 0.699 | **0.612** |
| fixed | hybrid + rerank | 0.348 | 0.547 | **0.775** | 0.579 |
| recursive | dense | 0.388 | 0.551 | 0.652 | 0.531 |
| recursive | hybrid | 0.377 | 0.551 | 0.652 | 0.538 |
| recursive | hybrid + rerank | 0.304 | 0.536 | 0.652 | 0.499 |
| semantic | dense | 0.359 | 0.591 | 0.703 | 0.541 |
| semantic | hybrid | 0.359 | **0.623** | 0.703 | 0.548 |
| semantic | hybrid + rerank | 0.377 | 0.620 | **0.775** | 0.594 |

What the numbers say:

- **Hybrid search is only slightly ahead of dense search.** On 46 answerable questions, gaps of
  a few hundredths are one or two questions: not a conclusive win.
- **The reranker does not pay off uniformly.** It raises recall@10 for two chunkings, but lowers
  the first ranks for fixed and recursive chunks.
- **Indexing each chunk under its title and headings helps ranking.** MRR of hybrid search went
  from 0.563 to 0.612 (fixed), 0.484 to 0.538 (recursive) and 0.535 to 0.548 (semantic), with
  recall@5 about unchanged ([before](eval/results/retrieval-body-only.md),
  [after](eval/results/retrieval.md)).
- **Multi-page questions are the weak point:** most miss at least one passage in the top 5.

Answer-level metrics (correctness, faithfulness, citation precision, refusal rate) are
implemented but **have not been run**: they need paid model calls.

## Run it

```bash
cp .env.example .env      # add ANTHROPIC_API_KEY, LLM_MODEL, JUDGE_MODEL
docker compose up --build
```

The first start downloads the corpus and the local models, then builds the index, which takes
several minutes on a CPU. Then open <http://localhost:8501> (interface) or
<http://localhost:8000/docs> (API). Without an API key, turn off answer generation in the
interface to explore retrieval.

## Architecture

```mermaid
flowchart LR
    D[Markdown, text, HTML, PDF] --> N[Normalise]
    N --> C[Chunk: fixed, recursive or semantic]
    C --> E[Embed and deduplicate]
    E --> Q[(Qdrant)]
    E --> B[(BM25)]
    U[Question] --> Q
    U --> B
    Q --> F[Weighted RRF]
    B --> F
    F --> R[Cross-encoder: 20 to 5]
    R --> T{Confident enough?}
    T -- no --> X[Structured refusal]
    T -- yes --> G[Claude: grounded answer]
    G --> V[Claude judge: one check per citation]
    V --> A[Answer, citations, confidence]
```

## Design decisions

| Decision | Reason |
|---|---|
| Passages are annotated by character span, not chunk ID | The three chunking strategies are compared on the same annotations. |
| One index per chunking strategy | Deduplication never crosses strategies. |
| Retrieval reads each chunk under its page title and headings | A passage often does not repeat the subject named in its heading. |
| Both indexes are built from one chunk list and checked for equality | A silent mismatch would corrupt fusion. |
| Reciprocal Rank Fusion | Uses ranks, so cosine and BM25 scores need no normalisation. |
| Abstention uses the reranker probability, not the RRF score | RRF encodes order only, not relevance. |
| Retrieved text stays in the user turn, inside tags it cannot close | Limits prompt injection through documents. |
| Native structured outputs, no forced tool call, no `temperature` | Recent Claude models reject both. |
| Responses cached by content, model and parameters | Reruns are reproducible and free. |

## Corpus

The English documentation of [FastAPI](https://github.com/fastapi/fastapi), pinned to release
0.170.1, MIT license. It is downloaded, not committed. The changelog, project administration
pages and the generated API reference are excluded.

## Evaluation

See [`eval/README.md`](eval/README.md). The full report compares the three chunking strategies and
dense, BM25, hybrid and reranked retrieval, then answer accuracy, faithfulness, citation
precision and refusal rates, with LLM calls and tokens per question.

```bash
python -m hybrid_rag.evaluation run --retrieval-only   # free, reproduces the table above
python -m hybrid_rag.evaluation run                    # adds answer metrics, billed
```

## Development

Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
ruff check . && pytest      # no API key, no network
python -m hybrid_rag download
python -m hybrid_rag ingest --strategy all
python -m hybrid_rag search "How do I run a task after the response?"
```

The embedded Qdrant allows one process at a time: stop the API before using the command line,
or set `QDRANT_URL` to a server.

## Known limitations and next steps

- No authentication or rate limiting; the services listen on localhost only. The API refuses
  writes sent by other web sites and host names outside `ALLOWED_HOSTS`, which does not make it
  safe to expose.
- Citation checks judge each claim against one source, so a claim that needs two sources
  together can be flagged although it is correct.
- Claims are split by punctuation rules, not parsed.
- The answering model probably saw this documentation during training: faithfulness and refusal tests
  matter more than accuracy alone.
- Prompt delimiting reduces injection risk but cannot remove it.
- The confidence weights are a heuristic, and the abstention threshold must be calibrated.
- The evaluation set is small and the default abstention threshold (0.05) is not calibrated:
  tuned on these same questions it would be 0.35, which needs a held-out set to be trusted.
- To measure: answer-level metrics, other fusion weights, a larger reranker, query
  decomposition for multi-page questions.
