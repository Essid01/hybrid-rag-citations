"""Strategy 3: cut where the meaning of consecutive sentences changes. Implemented without a library splitter.

1. Split the text into units (sentences; a code block is one unit).
2. Embed each unit together with its neighbours, to smooth out very short sentences.
3. Measure the cosine distance between consecutive windows.
4. Cut where the distance is in the top percentile of this document.
"""

import re

import numpy as np

from hybrid_rag.chunking.models import Chunk, make_chunks
from hybrid_rag.indexing.embedder import Embedder
from hybrid_rag.ingestion.models import Document

CODE_BLOCK = re.compile(r"^(`{3,}|~{3,}).*?^\1[ \t]*$", re.MULTILINE | re.DOTALL)
# A unit ends after sentence punctuation followed by a space, or at a line break.
BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")


def _prose_units(text: str, start: int, end: int) -> list[tuple[int, int]]:
    units = []
    position = start
    for match in BOUNDARY.finditer(text, start, end):
        units.append((position, match.start()))
        position = match.end()
    units.append((position, end))
    return [(a, b) for a, b in units if text[a:b].strip()]


def split_units(text: str) -> list[tuple[int, int]]:
    """Offsets of the sentences and code blocks of `text`, in order."""
    units: list[tuple[int, int]] = []
    position = 0
    for block in CODE_BLOCK.finditer(text):
        units += _prose_units(text, position, block.start())
        units.append((block.start(), block.end()))
        position = block.end()
    return units + _prose_units(text, position, len(text))


def _cap(units: list[tuple[int, int]], max_size: int) -> list[tuple[int, int]]:
    """Cut units longer than `max_size` (long code blocks), preferably at a line break."""
    capped = []
    for start, end in units:
        while end - start > max_size:
            capped.append((start, start + max_size))
            start += max_size
        capped.append((start, end))
    return capped


def split_semantic(
    document: Document,
    embedder: Embedder,
    max_size: int = 1600,
    min_size: int = 300,
    percentile: float = 90,
    window: int = 1,
) -> list[Chunk]:
    """Group consecutive units until the topic changes or `max_size` is reached."""
    units = _cap(split_units(document.text), max_size)
    if not units:
        return []
    windows = [
        document.text[units[max(0, i - window)][0] : units[min(len(units) - 1, i + window)][1]]
        for i in range(len(units))
    ]
    vectors = embedder.embed_documents(windows)
    # Vectors are normalised, so the dot product is the cosine similarity.
    distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(distances, percentile) if len(distances) else 0.0

    spans = []
    start, end = units[0]
    for (next_start, next_end), distance in zip(units[1:], distances, strict=True):
        topic_change = distance >= threshold and distance > 0 and end - start >= min_size
        if topic_change or next_end - start > max_size:
            spans.append((start, end))
            start = next_start
        end = next_end
    spans.append((start, end))
    return make_chunks(document, "semantic", spans)
