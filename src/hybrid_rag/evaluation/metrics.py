"""Retrieval metrics over annotated passages."""

from hybrid_rag.chunking.models import Chunk, Span

# A chunk covers a passage when they share this many characters, or half of a short passage.
MIN_OVERLAP = 100


def covers(chunk: Chunk, passage: Span) -> bool:
    needed = min(MIN_OVERLAP, max(1, (passage.end - passage.start + 1) // 2))
    return any(
        span.doc_id == passage.doc_id
        and min(span.end, passage.end) - max(span.start, passage.start) >= needed
        for span in chunk.spans
    )


def recall_at_k(ranked: list[Chunk], passages: list[Span], k: int) -> float:
    """Share of the relevant passages covered by the first `k` chunks."""
    if not passages:
        raise ValueError("recall is undefined without relevant passages")
    return sum(any(covers(c, p) for c in ranked[:k]) for p in passages) / len(passages)


def reciprocal_rank(ranked: list[Chunk], passages: list[Span]) -> float:
    """1 / rank of the first relevant chunk, 0 if none."""
    for rank, chunk in enumerate(ranked, start=1):
        if any(covers(chunk, p) for p in passages):
            return 1 / rank
    return 0.0
