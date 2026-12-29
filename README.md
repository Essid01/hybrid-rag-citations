# Hybrid RAG with verified citations

Question answering over technical documentation: dense and BM25 retrieval, rank fusion,
reranking, answers with inline citations that are verified against their sources.

**Status:** project skeleton. No results yet; only measured numbers will appear here.

## Corpus

The English documentation of [FastAPI](https://github.com/fastapi/fastapi), pinned to release
0.170.1 and distributed under the MIT license. It is downloaded, not committed:

```bash
python scripts/download_corpus.py
```

## Development

Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ruff check . && pytest
```

`make check` runs the same checks where `make` is available.
