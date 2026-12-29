"""Drop near-identical chunks before indexing."""

import logging

import numpy as np

from hybrid_rag.chunking.models import Chunk

logger = logging.getLogger(__name__)


def deduplicate(
    chunks: list[Chunk], vectors: np.ndarray, threshold: float = 0.95
) -> tuple[list[Chunk], np.ndarray]:
    """Keep the first of each group of chunks whose cosine similarity exceeds `threshold`.

    A dropped chunk is logged, and its location is recorded on the chunk that is kept so that
    evaluation still counts it as retrievable.
    """
    kept: list[Chunk] = []
    matrix = np.empty_like(vectors)
    for chunk, vector in zip(chunks, vectors, strict=True):
        if kept:
            similarities = matrix[: len(kept)] @ vector
            best = int(np.argmax(similarities))
            if similarities[best] > threshold:
                original = kept[best]
                logger.warning(
                    "Duplicate skipped: %s is %.3f similar to %s",
                    chunk.chunk_id,
                    similarities[best],
                    original.chunk_id,
                )
                kept[best] = original.model_copy(
                    update={"duplicates": original.duplicates + chunk.spans}
                )
                continue
        matrix[len(kept)] = vector
        kept.append(chunk)
    return kept, matrix[: len(kept)].copy()
