"""Strategy 2: follow the heading structure, split oversized sections recursively."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from hybrid_rag.chunking.models import Chunk, make_chunks
from hybrid_rag.ingestion.models import Document


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _group_sections(document: Document, size: int, min_size: int) -> list[tuple[int, int]]:
    """Merge a section shorter than `min_size` with the next one when both fit in `size`."""
    groups: list[tuple[int, int]] = []
    for section in document.sections:
        if groups:
            start, end = groups[-1]
            if end - start < min_size and section.end - start <= size:
                groups[-1] = (start, section.end)
                continue
        groups.append((section.start, section.end))
    return groups


def split_recursive(
    document: Document, size: int = 1200, overlap: int = 200, min_size: int = 200
) -> list[Chunk]:
    """One chunk per section; long sections are cut on paragraphs, lines, then words."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True
    )
    spans: list[tuple[int, int]] = []
    for start, end in _group_sections(document, size, min_size):
        start, end = _trim(document.text, start, end)
        if end - start <= size:
            if end > start:
                spans.append((start, end))
            continue
        for piece in splitter.create_documents([document.text[start:end]]):
            first = start + piece.metadata["start_index"]
            spans.append((first, first + len(piece.page_content)))
    return make_chunks(document, "recursive", spans)
