"""Hybrid retrieval pipeline that records scores and ranks at every stage."""

from typing import Literal

from pydantic import BaseModel

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing.embedder import Embedder
from hybrid_rag.indexing.index import ChunkIndex
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.reranker import Reranker

Mode = Literal["hybrid", "dense", "bm25"]


class Hit(BaseModel):
    chunk_id: str
    rank: int
    score: float


class Result(BaseModel):
    """A retrieved chunk with its history through the pipeline."""

    chunk: Chunk
    rank: int
    score: float
    dense_rank: int | None
    sparse_rank: int | None
    fusion_score: float
    rerank_score: float | None


class Trace(BaseModel):
    query: str
    mode: Mode
    dense: list[Hit]
    sparse: list[Hit]
    fused: list[Hit]
    results: list[Result]
    # How much the best passage looks relevant, in [0, 1]. Drives abstention.
    confidence: float


def _hits(pairs: list[tuple[str, float]]) -> list[Hit]:
    return [Hit(chunk_id=c, rank=i, score=s) for i, (c, s) in enumerate(pairs, start=1)]


class Retriever:
    def __init__(
        self,
        index: ChunkIndex,
        embedder: Embedder,
        reranker: Reranker | None,
        *,
        top_k: int = 10,
        candidates: int = 20,
        final_k: int = 5,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> None:
        self.index = index
        self._embedder = embedder
        self._reranker = reranker
        self.top_k = top_k
        self.candidates = candidates
        self.final_k = final_k
        self._weights = {"dense": dense_weight, "bm25": sparse_weight}

    def retrieve(self, query: str, mode: Mode = "hybrid", rerank: bool = True) -> Trace:
        query_vector = self._embedder.embed_query(query)
        dense = self.index.vector_store.search(query_vector, self.top_k) if mode != "bm25" else []
        sparse = self.index.bm25.search(query, self.top_k) if mode != "dense" else []
        fused = reciprocal_rank_fusion(
            {"dense": [c for c, _ in dense], "bm25": [c for c, _ in sparse]}, self._weights
        )[: self.candidates]

        fusion_scores = dict(fused)
        ordered = [chunk_id for chunk_id, _ in fused]
        rerank_scores: dict[str, float] = {}
        if rerank and self._reranker:
            texts = [self.index.chunks[c].search_text for c in ordered]
            rerank_scores = dict(zip(ordered, self._reranker.score(query, texts), strict=True))
            ordered.sort(key=lambda c: -rerank_scores[c])

        dense_ranks = {c: i for i, (c, _) in enumerate(dense, start=1)}
        sparse_ranks = {c: i for i, (c, _) in enumerate(sparse, start=1)}
        results = [
            Result(
                chunk=self.index.chunks[c],
                rank=rank,
                score=rerank_scores.get(c, fusion_scores[c]),
                dense_rank=dense_ranks.get(c),
                sparse_rank=sparse_ranks.get(c),
                fusion_score=fusion_scores[c],
                rerank_score=rerank_scores.get(c),
            )
            for rank, c in enumerate(ordered[: self.final_k], start=1)
        ]
        return Trace(
            query=query,
            mode=mode,
            dense=_hits(dense),
            sparse=_hits(sparse),
            fused=_hits(fused),
            results=results,
            confidence=self._confidence(query_vector, results),
        )

    def _confidence(self, query_vector: object, results: list[Result]) -> float:
        """Best reranker probability; without a reranker, best cosine similarity.

        RRF scores only encode ranks, so they say nothing about relevance.
        """
        if not results:
            return 0.0
        if results[0].rerank_score is not None:
            return results[0].rerank_score
        best = self.index.vector_store.search(query_vector, 1)
        return min(max(best[0][1], 0.0), 1.0) if best else 0.0
