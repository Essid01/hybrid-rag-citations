"""Load markdown, text, HTML and PDF files into `Document`s."""

import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from hybrid_rag.ingestion.markdown import LoadError, normalise, split_sections
from hybrid_rag.ingestion.models import Document, Page

SUPPORTED_SUFFIXES = (".md", ".txt", ".html", ".htm", ".pdf")
HTML_NOISE = ("script", "style", "nav", "header", "footer", "aside", "noscript")
HTML_BLOCKS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "li", "tr", "blockquote")


def _tidy(text: str) -> str:
    text = text.replace("\r\n", "\n")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _html(raw: str) -> tuple[str, str | None]:
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else None
    for tag in soup([*HTML_NOISE, "head"]):
        tag.decompose()

    blocks: list[str] = []

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, Tag) and child.name in HTML_BLOCKS:
                if child.name == "pre":
                    blocks.append(f"```\n{child.get_text().strip(chr(10))}\n```")
                    continue
                text = " ".join(child.get_text().split())
                if child.name[0] == "h" and child.name[1:].isdigit():
                    text = f"{'#' * int(child.name[1])} {text}"
                elif child.name == "li":
                    text = f"- {text}"
                blocks.append(text)
            elif isinstance(child, Tag):
                walk(child)
            elif type(child) is NavigableString and child.strip():
                blocks.append(" ".join(child.split()))

    walk(soup)
    return "\n\n".join(b for b in blocks if b), title


def _pdf(path: Path) -> tuple[str, tuple[Page, ...]]:
    try:
        texts = [_tidy(page.extract_text() or "") for page in PdfReader(path).pages]
    except (PyPdfError, ValueError, OSError) as error:
        raise LoadError(f"Unreadable PDF {path.name}: {error}") from error
    text = ""
    pages = []
    for number, content in enumerate(texts, start=1):
        if not content:
            continue
        text += "\n\n" if text else ""
        pages.append(Page(number=number, start=len(text), end=len(text) + len(content)))
        text += content
    return text, tuple(pages)


def load_file(path: Path, root: Path) -> Document:
    """Load a file of any supported format. `doc_id` is its path relative to `root`."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise LoadError(f"Unsupported format: {path.name}")

    title: str | None = None
    pages: tuple[Page, ...] = ()
    if suffix == ".pdf":
        text, pages = _pdf(path)
    else:
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as error:
            raise LoadError(f"{path.name} is not UTF-8 text") from error
        if suffix == ".md":
            text = normalise(raw, docs_dir=None)
        elif suffix == ".txt":
            text = _tidy(raw)
        else:
            text, title = _html(raw)

    if not text:
        raise LoadError(f"No text found in {path.name}")
    sections = split_sections(text)
    if title is None:
        title = next((s.heading_path[0] for s in sections if s.heading_path), path.stem)
    return Document(
        doc_id=path.relative_to(root).as_posix(),
        title=title,
        text=text,
        sections=sections,
        pages=pages,
    )
