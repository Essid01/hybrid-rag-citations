# Hybrid RAG with verified citations

Question answering over the FastAPI documentation: dense and BM25 retrieval, weighted rank
fusion, cross-encoder reranking, answers with inline citations that a judge model checks
against their sources, and a structured "I don't know".

## Results

Not measured yet. The evaluation suite is in place; this section will hold its numbers after a
run on the question set in [`eval/questions.yaml`](eval/questions.yaml).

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
| Both indexes are built from one chunk list and checked for equality | A silent mismatch would corrupt fusion. |
| Reciprocal Rank Fusion | Uses ranks, so cosine and BM25 scores need no normalisation. |
| Abstention uses the reranker probability, not the RRF score | RRF encodes order only, not relevance. |
| Retrieved text stays in the user turn, inside tags it cannot close | Limits prompt injection through documents. |
| Native structured outputs, no forced tool call, no `temperature` | Recent Claude models reject both. |
| Responses cached by content, model and parameters | Reruns are reproducible and free. |

Whether hybrid search actually beats dense search on this corpus is a question for the
evaluation, not an assumption of this README.

## Corpus

The English documentation of [FastAPI](https://github.com/fastapi/fastapi), pinned to release
0.170.1, MIT license. It is downloaded, not committed. The changelog, project administration
pages and the generated API reference are excluded.

## Evaluation

See [`eval/README.md`](eval/README.md). The report compares the three chunking strategies and
dense, BM25, hybrid and reranked retrieval, then answer accuracy, faithfulness, citation
precision and refusal rates, with LLM calls and tokens per question.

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

- No authentication or rate limiting; the services listen on localhost only.
- Citation checks judge each claim against one source, so a claim that needs two sources
  together can be flagged although it is correct.
- Claims are split by punctuation rules, not parsed.
- Claude probably saw this documentation during training: faithfulness and refusal tests
  matter more than accuracy alone.
- Prompt delimiting reduces injection risk but cannot remove it.
- The confidence weights are a heuristic, and the abstention threshold must be calibrated.
- To measure: heading context prepended to chunks, other fusion weights, a larger reranker.
