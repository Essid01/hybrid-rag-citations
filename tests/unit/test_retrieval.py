from pathlib import Path

import pytest

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing.embedder import HashEmbedder
from hybrid_rag.indexing.index import ChunkIndex
from hybrid_rag.indexing.vector_store import QdrantVectorStore
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.llm_reranker import LLMReranker
from hybrid_rag.retrieval.reranker import OverlapReranker
from hybrid_rag.retrieval.retriever import Retriever
from tests.fakes import FakeLLM
from tests.unit.test_indexing import CHUNKS, build


def test_rrf_matches_hand_computed_scores() -> None:
    fused = reciprocal_rank_fusion(
        {"dense": ["a", "b", "c"], "bm25": ["c", "a", "d"]},
        weights={"dense": 0.7, "bm25": 0.3},
        k=60,
    )

    scores = dict(fused)
    assert [item for item, _ in fused] == ["a", "c", "b", "d"]
    assert scores["a"] == pytest.approx(0.7 / 61 + 0.3 / 62)
    assert scores["c"] == pytest.approx(0.7 / 63 + 0.3 / 61)
    assert scores["b"] == pytest.approx(0.7 / 62)
    assert scores["d"] == pytest.approx(0.3 / 63)


def test_rrf_breaks_ties_deterministically() -> None:
    fused = reciprocal_rank_fusion({"x": ["b"], "y": ["a"]}, weights={"x": 1, "y": 1})

    assert [item for item, _ in fused] == ["a", "b"]


def retriever(tmp_path: Path, **options: object) -> Retriever:
    return Retriever(build(tmp_path), HashEmbedder(), OverlapReranker(), **options)


def test_every_stage_of_the_pipeline_is_inspectable(tmp_path: Path) -> None:
    trace = retriever(tmp_path, final_k=2).retrieve("filter returned data with response_model")

    assert trace.dense[0].rank == 1
    assert trace.sparse[0].chunk_id == CHUNKS[0].chunk_id
    assert len(trace.fused) == 3
    assert len(trace.results) == 2
    top = trace.results[0]
    assert (top.chunk.doc_id, top.dense_rank, top.sparse_rank) == ("a.md", 1, 1)
    assert top.rerank_score is not None
    assert 0 <= trace.confidence <= 1


@pytest.mark.parametrize(("mode", "empty"), [("dense", "sparse"), ("bm25", "dense")])
def test_single_retriever_modes(tmp_path: Path, mode: str, empty: str) -> None:
    trace = retriever(tmp_path).retrieve("response", mode=mode, rerank=False)

    assert getattr(trace, empty) == []
    assert trace.results


def test_an_unrelated_query_has_low_confidence(tmp_path: Path) -> None:
    subject = retriever(tmp_path)

    assert subject.retrieve("kubernetes helm ingress").confidence == 0
    assert subject.retrieve("background tasks response").confidence > 0.5


def test_the_llm_reranker_scales_and_bounds_grades() -> None:
    grades = iter([7, 42])
    llm = FakeLLM(lambda model, system, prompt: {"score": next(grades)})

    assert LLMReranker(llm, "judge").score("q", ["one", "two"]) == [0.7, 1.0]


def test_the_reranker_reads_the_headings_of_a_chunk(tmp_path) -> None:
    seen: list[str] = []

    class Recorder:
        name = "recorder"

        def score(self, query: str, texts: list[str]) -> list[float]:
            seen.extend(texts)
            return [0.0] * len(texts)

    chunk = Chunk(
        doc_id="cors.md", index=0, strategy="fixed", title="CORS", heading_path=("Origins",),
        page=None, start=0, end=4, text="List",
    )  # fmt: skip
    index = ChunkIndex.build([chunk], HashEmbedder(), QdrantVectorStore.in_memory("h"), tmp_path)

    Retriever(index, HashEmbedder(), Recorder()).retrieve("origins")

    assert seen == ["CORS > Origins\n\nList"]
