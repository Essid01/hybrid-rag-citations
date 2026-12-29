from hybrid_rag.chunking.recursive import split_recursive
from hybrid_rag.chunking.semantic import split_semantic, split_units
from hybrid_rag.indexing.embedder import HashEmbedder
from hybrid_rag.ingestion.markdown import split_sections
from hybrid_rag.ingestion.models import Document


def make_document(text: str) -> Document:
    return Document(doc_id="d.md", title="d", text=text, sections=split_sections(text))


def test_recursive_keeps_small_sections_whole_and_splits_large_ones() -> None:
    small = "## Small\n\n" + "short sentence. " * 15
    large = "## Large\n\n" + "a much longer paragraph. " * 40
    document = make_document(f"{small}\n\n{large}")

    chunks = split_recursive(document, size=400, overlap=50)

    assert chunks[0].text == small.strip()
    assert [c.heading_path for c in chunks[1:]] == [("Large",)] * (len(chunks) - 1)
    assert len(chunks) > 2
    assert all(c.text == document.text[c.start : c.end] and len(c.text) <= 400 for c in chunks)


def test_recursive_attaches_a_lone_heading_to_the_next_section() -> None:
    document = make_document("# Title\n\n## First\n\n" + "content here. " * 20)

    chunks = split_recursive(document, size=600, overlap=50)

    assert len(chunks) == 1
    assert chunks[0].text.startswith("# Title")


def test_units_are_sentences_and_whole_code_blocks() -> None:
    text = "One. Two!\n\n```py\na = 1. \n\nb = 2\n```\nThree?"

    assert [text[a:b] for a, b in split_units(text)] == [
        "One.",
        "Two!",
        "```py\na = 1. \n\nb = 2\n```",
        "Three?",
    ]


def test_semantic_cuts_where_the_topic_changes() -> None:
    cats = "Cats purr softly. Cats chase mice. Cats purr and chase."
    sql = "SQL joins tables. SQL filters rows. SQL joins and filters."
    document = make_document(f"{cats} {sql}")

    chunks = split_semantic(document, HashEmbedder(), max_size=500, min_size=0, percentile=90)

    assert [c.text for c in chunks] == [cats, sql]


def test_semantic_respects_the_maximum_size() -> None:
    document = make_document("Same words again. " * 40)

    chunks = split_semantic(document, HashEmbedder(), max_size=120, min_size=0, percentile=95)

    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.text == document.text[c.start : c.end] for c in chunks)
    assert chunks[-1].end == len(document.text.rstrip())
