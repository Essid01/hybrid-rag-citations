from pathlib import Path

import pytest

from hybrid_rag.chunking.models import Chunk, Span
from hybrid_rag.evaluation.dataset import DatasetError, Question, load_dataset, resolve
from hybrid_rag.evaluation.metrics import covers, recall_at_k, reciprocal_rank
from hybrid_rag.evaluation.report import render
from hybrid_rag.evaluation.runner import summarise_generation
from hybrid_rag.ingestion.markdown import split_sections
from hybrid_rag.ingestion.models import Document


def chunk(doc: str, start: int, end: int, *duplicates: Span) -> Chunk:
    return Chunk(
        doc_id=doc, index=start, strategy="fixed", title=doc, heading_path=(), page=None,
        start=start, end=end, text="x" * (end - start), duplicates=duplicates,
    )  # fmt: skip


def span(doc: str, start: int, end: int) -> Span:
    return Span(doc_id=doc, start=start, end=end)


PASSAGES = [span("a", 0, 400), span("b", 0, 40)]
RANKED = [chunk("c", 0, 500), chunk("a", 300, 800), chunk("a", 350, 900), chunk("b", 10, 300)]


def test_recall_at_k_counts_covered_passages() -> None:
    assert [recall_at_k(RANKED, PASSAGES, k) for k in (1, 2, 3, 4)] == [0, 0.5, 0.5, 1]


def test_reciprocal_rank_uses_the_first_relevant_chunk() -> None:
    assert reciprocal_rank(RANKED, PASSAGES) == 0.5
    assert reciprocal_rank(RANKED[:1], PASSAGES) == 0


def test_a_marginal_overlap_does_not_count() -> None:
    assert not covers(chunk("a", 390, 900), span("a", 0, 400))


def test_a_removed_duplicate_still_counts_through_the_kept_chunk() -> None:
    assert covers(chunk("z", 0, 200, span("a", 0, 200)), span("a", 0, 400))


def test_recall_without_passages_is_an_error() -> None:
    with pytest.raises(ValueError):
        recall_at_k(RANKED, [], 5)


TEXT = "# Top\n\nintro\n\n## One\n\nfirst body\n\n### Deep\n\ndeeper\n\n## Two\n\nsecond body"
DOCS = {"d.md": Document(doc_id="d.md", title="Top", text=TEXT, sections=split_sections(TEXT))}


def question(**overrides: object) -> Question:
    values = {"id": "q1", "category": "simple", "question": "?", "reference_answer": "a"}
    return Question.model_validate(values | overrides)


def test_a_section_includes_its_subsections() -> None:
    [found] = resolve(question(relevant=[{"doc": "d.md", "section": "One"}]), DOCS)

    assert TEXT[found.start : found.end].startswith("## One")
    assert "deeper" in TEXT[found.start : found.end]
    assert "second body" not in TEXT[found.start : found.end]


def test_a_quote_is_located_exactly() -> None:
    [found] = resolve(question(relevant=[{"doc": "d.md", "quote": "second body"}]), DOCS)

    assert TEXT[found.start : found.end] == "second body"


@pytest.mark.parametrize(
    "passage",
    [
        {"doc": "nope.md", "section": "One"},
        {"doc": "d.md", "section": "Three"},
        {"doc": "d.md", "quote": "absent"},
    ],
)
def test_wrong_annotations_are_reported(passage: dict) -> None:
    with pytest.raises(DatasetError):
        resolve(question(relevant=[passage]), DOCS)


@pytest.mark.parametrize(
    "overrides",
    [
        {"category": "unanswerable"},
        {"relevant": []},
        {"category": "multi_hop", "relevant": [{"doc": "d.md", "section": "One"}]},
    ],
)
def test_inconsistent_questions_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError):
        question(**overrides)


def test_the_example_file_is_valid() -> None:
    questions = load_dataset(Path(__file__).parents[2] / "eval" / "questions.example.yaml")

    assert {q.category for q in questions} == {
        "simple", "multi_hop", "unanswerable", "ambiguous",
    }  # fmt: skip


def row(category: str, refused: bool, **values: object) -> dict:
    usage = {"calls": 2, "cached_calls": 0, "input_tokens": 100, "output_tokens": 10}
    base = {"id": "q", "category": category, "refused": refused, "usage": usage,
            "citations": 0, "supported_citations": 0, "citation_coverage": None,
            "correct": None, "faithful": None}  # fmt: skip
    return base | values


def test_generation_metrics() -> None:
    rows = [
        row("simple", False, correct=True, faithful=True, citations=4, supported_citations=3,
            citation_coverage=1.0),
        row("simple", True, correct=False),
        row("unanswerable", True),
        row("unanswerable", False, faithful=False, citation_coverage=0.0),
        {"id": "q", "category": "simple", "error": "boom"},
    ]  # fmt: skip

    summary = summarise_generation(rows)

    assert summary["answer_accuracy"] == 0.5
    assert summary["faithfulness"] == 0.5
    assert summary["citation_precision"] == 0.75
    assert summary["correct_refusal_rate"] == 0.5
    assert summary["false_refusal_rate"] == 0.5
    assert summary["errors"] == 1


def test_the_report_renders_retrieval_and_failures() -> None:
    run = {"strategy": "fixed", "mode": "hybrid", "rerank": True,
           "metrics": {"recall@5": 0.5},
           "per_question": [{"id": "q7", "recall@5": 0.0}]}  # fmt: skip

    text = render({"metadata": {"questions": 1}, "retrieval": [run]})

    assert "| fixed | hybrid + rerank | 0.500 |" in text
    assert "q7" in text
