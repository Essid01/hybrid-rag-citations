"""Wire the components together from the settings. Used by the CLI, API and evaluation."""

import json
import logging
import threading
from functools import cached_property
from pathlib import Path

from hybrid_rag.cache import DiskCache
from hybrid_rag.chunking.strategies import Strategy, chunk_document
from hybrid_rag.config import Settings
from hybrid_rag.generation.pipeline import RagPipeline
from hybrid_rag.indexing.embedder import CachedEmbedder, Embedder, SentenceTransformerEmbedder
from hybrid_rag.indexing.index import ChunkIndex
from hybrid_rag.indexing.vector_store import QdrantVectorStore
from hybrid_rag.ingestion.loaders import SUPPORTED_SUFFIXES, load_file
from hybrid_rag.ingestion.markdown import iter_pages, load_markdown
from hybrid_rag.ingestion.models import Document
from hybrid_rag.llm.client import AnthropicLLMClient, CachedLLMClient, LLMClient
from hybrid_rag.retrieval.reranker import CrossEncoderReranker, Reranker
from hybrid_rag.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)


class ConfigurationError(RuntimeError):
    """A required setting is missing."""


class RagService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._indexes: dict[Strategy, ChunkIndex] = {}
        self.lock = threading.RLock()

    @property
    def corpus_dir(self) -> Path:
        return self.settings.data_dir / "raw" / "fastapi" / "docs" / "en" / "docs"

    @property
    def uploads_dir(self) -> Path:
        return self.settings.data_dir / "uploads"

    @cached_property
    def cache(self) -> DiskCache:
        return DiskCache(self.settings.cache_dir / "cache.db")

    @cached_property
    def embedder(self) -> Embedder:
        inner = self._embedder or SentenceTransformerEmbedder(self.settings.embedding_model)
        return CachedEmbedder(inner, self.cache)

    @cached_property
    def reranker(self) -> Reranker:
        if self._reranker:
            return self._reranker
        if self.settings.reranker_type == "llm":
            from hybrid_rag.retrieval.llm_reranker import LLMReranker

            return LLMReranker(self.llm, self._require("judge_model"))
        return CrossEncoderReranker(self.settings.reranker_model)

    @cached_property
    def llm(self) -> LLMClient:
        client = self._llm
        if client is None:
            key = self.settings.anthropic_api_key
            client = AnthropicLLMClient(key.get_secret_value() if key else None)
        if self.settings.llm_cache_enabled:
            return CachedLLMClient(client, self.cache)
        return client

    @cached_property
    def _qdrant(self) -> object:
        return QdrantVectorStore.make_client(
            self.settings.qdrant_url, self.settings.data_dir / "index" / "qdrant"
        )

    def _require(self, name: str) -> str:
        value = getattr(self.settings, name)
        if not value:
            raise ConfigurationError(f"Set {name.upper()} in the environment or in .env.")
        return value

    def load_documents(self) -> list[Document]:
        """The corpus pages followed by the uploaded files."""
        documents = []
        if self.corpus_dir.is_dir():
            docs_dir = self.corpus_dir.resolve()
            documents = [load_markdown(path, docs_dir) for path in iter_pages(docs_dir)]
        if self.uploads_dir.is_dir():
            documents += [
                load_file(path, root=self.uploads_dir.parent)
                for path in sorted(self.uploads_dir.iterdir())
                if path.suffix.lower() in SUPPORTED_SUFFIXES
            ]
        if not documents:
            raise FileNotFoundError(
                "No documents found. Run `python -m hybrid_rag download` first."
            )
        return documents

    def _store_and_dir(self, strategy: Strategy) -> tuple[QdrantVectorStore, Path]:
        store = QdrantVectorStore(self._qdrant, f"chunks_{strategy}")
        return store, self.settings.data_dir / "index" / strategy

    def ingest(self, strategy: Strategy) -> dict[str, int | str]:
        """(Re)build both indexes for one chunking strategy."""
        with self.lock:
            documents = self.load_documents()
            chunks = [
                chunk
                for document in documents
                for chunk in chunk_document(document, strategy, self.embedder)
            ]
            store, directory = self._store_and_dir(strategy)
            index = ChunkIndex.build(
                chunks, self.embedder, store, directory, self.settings.dedup_threshold
            )
            self._indexes[strategy] = index
            summary = {
                "strategy": strategy,
                "documents": len(documents),
                "chunks": len(index.chunks),
                "duplicates": len(chunks) - len(index.chunks),
            }
            (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            return summary

    def index(self, strategy: Strategy) -> ChunkIndex:
        with self.lock:
            if strategy not in self._indexes:
                self._indexes[strategy] = ChunkIndex.load(*self._store_and_dir(strategy))
            return self._indexes[strategy]

    def retriever(self, strategy: Strategy | None = None, final_k: int | None = None) -> Retriever:
        s = self.settings
        return Retriever(
            self.index(strategy or s.chunking_strategy),
            self.embedder,
            self.reranker,
            top_k=s.top_k,
            candidates=s.rerank_candidates,
            final_k=final_k or s.final_k,
            dense_weight=s.dense_weight,
            sparse_weight=s.sparse_weight,
        )

    def pipeline(self, strategy: Strategy | None = None) -> RagPipeline:
        return RagPipeline(
            self.retriever(strategy),
            self.llm,
            model=self._require("llm_model"),
            judge_model=self._require("judge_model"),
            threshold=self.settings.abstention_threshold,
        )
