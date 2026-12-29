import pytest

from hybrid_rag.chunking.fixed import split_fixed
from hybrid_rag.ingestion.markdown import split_sections
from hybrid_rag.ingestion.models import Document


def make_document(text: str) -> Document:
    return Document(doc_id="d.md", title="d", text=text, sections=split_sections(text))


TEXT = "# A\n\n" + "alpha beta gamma delta. " * 20 + "\n\n## B\n\n" + "    indented = code\n" * 20


def test_every_chunk_is_an_exact_slice_of_the_document() -> None:
    chunks = split_fixed(make_document(TEXT), size=100, overlap=20)

    assert [c.text for c in chunks] == [TEXT[c.start : c.end] for c in chunks]
    assert all(len(c.text) <= 100 for c in chunks)


def test_chunks_cover_the_document_with_the_requested_overlap() -> None:
    chunks = split_fixed(make_document(TEXT), size=100, overlap=20)

    assert (chunks[0].start, chunks[-1].end) == (0, len(TEXT))
    assert [b.start for b in chunks[1:]] == [a.end - 20 for a in chunks[:-1]]


def test_chunks_carry_their_metadata() -> None:
    chunks = split_fixed(make_document(TEXT), size=100, overlap=20)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {(c.doc_id, c.strategy) for c in chunks} == {("d.md", "fixed")}
    # The heading path is the one in force where the chunk starts.
    assert (chunks[0].heading_path, chunks[-1].heading_path) == (("A",), ("A", "B"))


def test_repetitive_text_keeps_increasing_offsets() -> None:
    chunks = split_fixed(make_document("x" * 250), size=100, overlap=20)

    assert [(c.start, c.end) for c in chunks] == [(0, 100), (80, 180), (160, 250)]


def test_short_and_empty_documents() -> None:
    assert [c.text for c in split_fixed(make_document("short"), size=100, overlap=20)] == ["short"]
    assert split_fixed(make_document(""), size=100, overlap=20) == []


@pytest.mark.parametrize("overlap", [-1, 100, 150])
def test_invalid_overlap_is_rejected(overlap: int) -> None:
    with pytest.raises(ValueError):
        split_fixed(make_document(TEXT), size=100, overlap=overlap)
