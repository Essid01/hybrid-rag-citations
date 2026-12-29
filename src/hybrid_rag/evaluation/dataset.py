"""Evaluation questions and the passages that answer them.

Passages are located in documents, not in chunks, so the same annotations serve every
chunking strategy.
"""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from hybrid_rag.chunking.models import Span
from hybrid_rag.ingestion.models import Document

Category = Literal["simple", "multi_hop", "unanswerable", "ambiguous"]


class DatasetError(ValueError):
    pass


class Passage(BaseModel):
    """Where the answer is: a section (`A > B`), or an exact quote for more precision."""

    model_config = ConfigDict(extra="forbid")

    doc: str
    section: str | None = None
    quote: str | None = None

    @model_validator(mode="after")
    def _one_locator(self) -> Self:
        if bool(self.section) == bool(self.quote):
            raise ValueError("give exactly one of `section` or `quote`")
        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    question: str
    reference_answer: str | None = None
    relevant: list[Passage] = []

    @property
    def answerable(self) -> bool:
        return self.category != "unanswerable"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.answerable:
            if self.relevant or self.reference_answer:
                raise ValueError("an unanswerable question has no passage and no answer")
        elif not self.relevant or not self.reference_answer:
            raise ValueError("`relevant` and `reference_answer` are required")
        if self.category == "multi_hop" and len({p.doc for p in self.relevant}) < 2:
            raise ValueError("a multi_hop question needs passages from two documents")
        return self


def load_dataset(path: Path) -> list[Question]:
    if not path.is_file():
        raise DatasetError(f"{path} does not exist. See eval/README.md for the format.")
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    try:
        questions = [Question.model_validate(entry) for entry in entries]
    except ValidationError as error:
        raise DatasetError(f"Invalid question in {path}: {error}") from error
    ids = [q.id for q in questions]
    if duplicated := sorted({i for i in ids if ids.count(i) > 1}):
        raise DatasetError(f"Duplicated ids: {', '.join(duplicated)}")
    if not questions:
        raise DatasetError(f"{path} contains no question yet.")
    return questions


def _locate_section(document: Document, section: str) -> Span:
    wanted = tuple(part.strip() for part in section.split(">"))
    matches = [s for s in document.sections if s.heading_path[-len(wanted) :] == wanted]
    if len(matches) != 1:
        available = "; ".join(" > ".join(s.heading_path) for s in document.sections)
        problem = "ambiguous" if matches else "unknown"
        raise DatasetError(f"{document.doc_id}: {problem} section '{section}'. Has: {available}")
    path = matches[0].heading_path
    # A section includes its subsections.
    end = max(s.end for s in document.sections if s.heading_path[: len(path)] == path)
    return Span(doc_id=document.doc_id, start=matches[0].start, end=end)


def _locate_quote(document: Document, quote: str) -> Span:
    start = document.text.find(quote.strip())
    if start < 0:
        raise DatasetError(f"{document.doc_id}: quote not found: '{quote[:80]}'")
    return Span(doc_id=document.doc_id, start=start, end=start + len(quote.strip()))


def resolve(question: Question, documents: dict[str, Document]) -> list[Span]:
    """Turn the annotations of a question into character spans."""
    spans = []
    for passage in question.relevant:
        document = documents.get(passage.doc)
        if document is None:
            raise DatasetError(f"{question.id}: unknown document '{passage.doc}'")
        if passage.quote:
            spans.append(_locate_quote(document, passage.quote))
        else:
            spans.append(_locate_section(document, passage.section or ""))
    return spans
