"""Select a chunking strategy by name."""

from typing import Literal, get_args

from hybrid_rag.chunking.fixed import split_fixed
from hybrid_rag.chunking.models import Chunk
from hybrid_rag.chunking.recursive import split_recursive
from hybrid_rag.chunking.semantic import split_semantic
from hybrid_rag.indexing.embedder import Embedder
from hybrid_rag.ingestion.models import Document

Strategy = Literal["fixed", "recursive", "semantic"]
STRATEGIES: tuple[Strategy, ...] = get_args(Strategy)


def chunk_document(document: Document, strategy: Strategy, embedder: Embedder) -> list[Chunk]:
    match strategy:
        case "fixed":
            return split_fixed(document)
        case "recursive":
            return split_recursive(document)
        case "semantic":
            return split_semantic(document, embedder)
