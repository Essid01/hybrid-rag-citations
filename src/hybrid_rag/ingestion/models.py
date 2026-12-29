"""Data models produced by the loaders."""

from pydantic import BaseModel, ConfigDict


class Section(BaseModel):
    """Span of the normalised text that belongs to one heading."""

    model_config = ConfigDict(frozen=True)

    heading_path: tuple[str, ...]
    start: int
    end: int


class Page(BaseModel):
    """Span of the text that comes from one page of a paginated source."""

    model_config = ConfigDict(frozen=True)

    number: int
    start: int
    end: int


class Document(BaseModel):
    """A normalised document. Character offsets always refer to `text`."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str
    text: str
    sections: tuple[Section, ...]
    pages: tuple[Page, ...] = ()
