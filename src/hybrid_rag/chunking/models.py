"""Chunk model shared by all chunking strategies."""

from pydantic import BaseModel, ConfigDict

from hybrid_rag.ingestion.models import Document


class Span(BaseModel):
    """A passage of a document, by character offsets."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    start: int
    end: int


class Chunk(BaseModel):
    """A passage of a document: `text` is exactly `document.text[start:end]`."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    index: int
    strategy: str
    title: str
    heading_path: tuple[str, ...]
    page: int | None
    start: int
    end: int
    text: str
    # Near-identical passages dropped by deduplication and represented by this chunk.
    duplicates: tuple[Span, ...] = ()

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.index}"

    @property
    def search_text(self) -> str:
        """The text retrieval reads: the chunk under its page title and section headings."""
        headings = self.heading_path
        if not headings or headings[0] != self.title:
            headings = (self.title, *headings)
        return " > ".join(headings) + "\n\n" + self.text

    @property
    def spans(self) -> tuple[Span, ...]:
        """Every passage of the corpus this chunk stands for."""
        return (Span(doc_id=self.doc_id, start=self.start, end=self.end), *self.duplicates)


def make_chunks(document: Document, strategy: str, spans: list[tuple[int, int]]) -> list[Chunk]:
    """Build the chunks of `document` from character offsets."""
    chunks = []
    for index, (start, end) in enumerate(spans):
        path = next((s.heading_path for s in reversed(document.sections) if s.start <= start), ())
        page = next((p.number for p in reversed(document.pages) if p.start <= start), None)
        chunks.append(
            Chunk(
                doc_id=document.doc_id,
                index=index,
                strategy=strategy,
                title=document.title,
                heading_path=path,
                page=page,
                start=start,
                end=end,
                text=document.text[start:end],
            )
        )
    return chunks
