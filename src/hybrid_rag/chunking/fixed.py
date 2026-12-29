"""Strategy 1: fixed-size chunks with overlap (baseline)."""

from langchain_text_splitters import CharacterTextSplitter

from hybrid_rag.chunking.models import Chunk, make_chunks
from hybrid_rag.ingestion.models import Document


def split_fixed(document: Document, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    """Cut `document.text` into chunks of `size` characters sharing `overlap` characters.

    Raises:
        ValueError: if `overlap` is negative or not smaller than `size`.
    """
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be in [0, size), got size={size} overlap={overlap}")
    if not document.text:
        return []
    # An empty separator splits between characters; keeping whitespace keeps offsets exact.
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=size,
        chunk_overlap=overlap,
        add_start_index=True,
        strip_whitespace=False,
    )
    spans = [
        (piece.metadata["start_index"], piece.metadata["start_index"] + len(piece.page_content))
        for piece in splitter.create_documents([document.text])
    ]
    return make_chunks(document, "fixed", spans)
