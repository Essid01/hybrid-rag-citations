from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from hybrid_rag.cache import DiskCache
from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing.bm25 import BM25Index, tokenize
from hybrid_rag.indexing.dedup import deduplicate
from hybrid_rag.indexing.embedder import CachedEmbedder, HashEmbedder
from hybrid_rag.indexing.index import ChunkIndex, IndexSyncError
from hybrid_rag.indexing.vector_store import QdrantVectorStore


def chunk(doc: str, text: str, index: int = 0) -> Chunk:
    return Chunk(
        doc_id=doc, index=index, strategy="fixed", title=doc, heading_path=(), page=None,
        start=0, end=len(text), text=text,
    )  # fmt: skip


CHUNKS = [
    chunk("a.md", "Use response_model to filter the returned data."),
    chunk("b.md", "Background tasks run after the response is sent."),
    chunk("c.md", "Declare a path parameter with curly braces."),
]


def build(tmp_path: Path, chunks: list[Chunk] = CHUNKS) -> ChunkIndex:
    return ChunkIndex.build(chunks, HashEmbedder(), QdrantVectorStore.in_memory("t"), tmp_path)


def test_tokenizer_keeps_identifiers_and_their_parts() -> None:
    assert tokenize("Set response_model in APIRouter!") == [
        "set", "response_model", "response", "model", "in", "apirouter", "api", "router",
    ]  # fmt: skip


def test_bm25_returns_only_chunks_sharing_a_term() -> None:
    index = BM25Index([(c.chunk_id, c.text) for c in CHUNKS])

    assert [chunk_id for chunk_id, _ in index.search("response_model", k=5)] == ["a.md#0", "b.md#0"]
    assert index.search("kubernetes", k=5) == []


def test_near_duplicates_are_dropped_and_remembered(caplog: pytest.LogCaptureFixture) -> None:
    chunks = [CHUNKS[0], chunk("copy.md", CHUNKS[0].text), CHUNKS[1]]
    vectors = HashEmbedder().embed_documents([c.text for c in chunks])

    kept, kept_vectors = deduplicate(chunks, vectors, threshold=0.95)

    assert [c.doc_id for c in kept] == ["a.md", "b.md"]
    assert [s.doc_id for s in kept[0].spans] == ["a.md", "copy.md"]
    assert kept_vectors.shape[0] == 2
    assert "copy.md#0" in caplog.text


def test_dense_and_lexical_indexes_hold_the_same_chunks(tmp_path: Path) -> None:
    index = build(tmp_path, [*CHUNKS, chunk("copy.md", CHUNKS[0].text)])

    ids = {c.chunk_id for c in index.chunks.values()}
    assert index.vector_store.ids() == ids == set(index.bm25.ids)
    assert len(ids) == 3
    index.verify_sync()


def test_a_desynchronised_index_is_detected(tmp_path: Path) -> None:
    index = build(tmp_path)
    index.vector_store.reset(dimension=HashEmbedder().dimension)

    with pytest.raises(IndexSyncError):
        index.verify_sync()


def test_rebuilding_removes_stale_vectors_and_reload_works(tmp_path: Path) -> None:
    store = QdrantVectorStore.in_memory("t")
    ChunkIndex.build(CHUNKS, HashEmbedder(), store, tmp_path)
    ChunkIndex.build(CHUNKS[:1], HashEmbedder(), store, tmp_path)

    reloaded = ChunkIndex.load(store, tmp_path)

    assert list(reloaded.chunks) == ["a.md#0"]
    assert store.ids() == {"a.md#0"}


def test_embeddings_are_cached(tmp_path: Path) -> None:
    class Counting(HashEmbedder):
        calls: ClassVar[list[int]] = []

        def embed_documents(self, texts: list[str]) -> np.ndarray:
            self.calls.append(len(texts))
            return super().embed_documents(texts)

    embedder = CachedEmbedder(Counting(), DiskCache(tmp_path / "cache.db"))
    first = embedder.embed_documents(["a b", "c d"])
    second = embedder.embed_documents(["a b", "c d", "e f"])

    assert Counting.calls == [2, 1]
    np.testing.assert_allclose(first, second[:2])


def test_a_similar_but_different_chunk_is_not_credited_to_the_kept_one() -> None:
    chunks = [CHUNKS[0], chunk("other.md", CHUNKS[0].text.upper())]
    vectors = HashEmbedder().embed_documents([c.text for c in chunks])

    kept, _ = deduplicate(chunks, vectors, threshold=0.95)

    # Dropped as a near-duplicate, but its content is not what the kept chunk says.
    assert [s.doc_id for s in kept[0].spans] == ["a.md"]


def headed_chunk() -> Chunk:
    return Chunk(
        doc_id="cors.md", index=0, strategy="fixed", title="CORS",
        heading_path=("CORS", "Allowed origins"), page=None,
        start=0, end=12, text="List them here.",
    )  # fmt: skip


def test_search_text_starts_with_the_title_and_headings_once() -> None:
    assert headed_chunk().search_text == "CORS > Allowed origins\n\nList them here."
    assert chunk("a.md", "Body.").search_text == "a.md\n\nBody."


def test_both_indexes_find_a_chunk_by_its_heading(tmp_path: Path) -> None:
    index = build(tmp_path, [*CHUNKS, headed_chunk()])
    embedder = HashEmbedder()

    assert index.bm25.search("origins", k=1)[0][0] == "cors.md#0"
    assert (
        index.vector_store.search(embedder.embed_query("allowed origins"), 1)[0][0] == "cors.md#0"
    )


def test_headings_do_not_hide_a_duplicate_body(tmp_path: Path) -> None:
    copy = headed_chunk().model_copy(update={"doc_id": "other.md", "title": "Elsewhere"})

    index = build(tmp_path, [headed_chunk(), copy])

    assert list(index.chunks) == ["cors.md#0"]
