"""The dense and lexical indexes, always built from the same chunks."""

import logging
from pathlib import Path

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing.bm25 import BM25Index
from hybrid_rag.indexing.dedup import deduplicate
from hybrid_rag.indexing.embedder import Embedder
from hybrid_rag.indexing.vector_store import VectorStore

logger = logging.getLogger(__name__)
CHUNKS_FILE = "chunks.jsonl"


class IndexSyncError(RuntimeError):
    """The dense and lexical indexes do not hold the same chunks."""


class ChunkIndex:
    def __init__(self, chunks: list[Chunk], vector_store: VectorStore) -> None:
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.vector_store = vector_store
        self.bm25 = BM25Index([(c.chunk_id, c.search_text) for c in chunks])

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        embedder: Embedder,
        vector_store: VectorStore,
        directory: Path,
        dedup_threshold: float = 0.95,
    ) -> "ChunkIndex":
        """Embed, deduplicate and index `chunks`, replacing the previous content."""
        # Duplicates are judged on the body alone: the same passage under two headings is one.
        body_vectors = embedder.embed_documents([c.text for c in chunks])
        kept, _ = deduplicate(chunks, body_vectors, dedup_threshold)
        kept_vectors = embedder.embed_documents([c.search_text for c in kept])
        vector_store.reset(embedder.dimension)
        vector_store.add(
            [c.chunk_id for c in kept],
            kept_vectors,
            [
                {
                    "doc_id": c.doc_id,
                    "index": c.index,
                    "section": " > ".join(c.heading_path),
                    "strategy": c.strategy,
                    "characters": len(c.text),
                }
                for c in kept
            ],
        )
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / CHUNKS_FILE).open("w", encoding="utf-8", newline="\n") as file:
            file.writelines(c.model_dump_json() + "\n" for c in kept)
        logger.info("Indexed %d chunks (%d duplicates)", len(kept), len(chunks) - len(kept))
        index = cls(kept, vector_store)
        index.verify_sync()
        return index

    @classmethod
    def load(cls, vector_store: VectorStore, directory: Path) -> "ChunkIndex":
        path = directory / CHUNKS_FILE
        if not path.is_file():
            raise FileNotFoundError(f"No index in {directory}. Run `python -m hybrid_rag ingest`.")
        with path.open(encoding="utf-8") as file:
            index = cls([Chunk.model_validate_json(line) for line in file], vector_store)
        index.verify_sync()
        return index

    def verify_sync(self) -> None:
        dense, lexical = self.vector_store.ids(), set(self.bm25.ids)
        if dense != lexical or lexical != set(self.chunks):
            raise IndexSyncError(
                f"{len(dense - lexical)} chunks only in the dense index, "
                f"{len(lexical - dense)} only in BM25. Run the ingestion again."
            )
