"""Load MkDocs markdown into clean text.

Code is never rewritten: cleaning only applies to prose, and included code samples are
inlined where the documentation refers to them.
"""

import re
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path

from hybrid_rag.ingestion.models import Document, Section


class LoadError(RuntimeError):
    """A document cannot be turned into clean text."""


# Pages that would pollute retrieval: changelog, project administration and translation
# tooling, plus `reference/`, whose content is generated from docstrings at build time.
EXCLUDED_PAGES = (
    "_llm-test.md",
    "about/*",
    "agent-banner.md",
    "contributing.md",
    "external-links.md",
    "fastapi-people.md",
    "help-fastapi.md",
    "management*.md",
    "newsletter.md",
    "reference/*",
    "release-notes.md",
    "resources/*",
    "translation*.md",
)


def iter_pages(docs_dir: Path) -> list[Path]:
    """List the pages that belong to the corpus, in a stable order."""
    pages = []
    for path in docs_dir.rglob("*.md"):
        name = path.relative_to(docs_dir).as_posix()
        if not any(fnmatchcase(name, pattern) for pattern in EXCLUDED_PAGES):
            pages.append(path)
    return sorted(pages, key=lambda p: p.relative_to(docs_dir).as_posix())


FENCE = re.compile(r"^\s*(?P<marker>`{3,}|~{3,})\s*(?P<info>.*?)\s*$")
INCLUDE = re.compile(r"^\s*\{(?:\*|!>?)\s*(?P<path>\S+?)(?P<options>\s.*?)?\s*[*!]\}\s*$")
LINE_RANGES = re.compile(r"\bln\[(?P<ranges>[^\]]*)\]")
HEADING = re.compile(r"^(?P<marks>#{1,6})\s+(?P<title>.+?)\s*$")

FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)")
COMMENT_OR_STYLE = re.compile(r"<!--.*?-->|<style\b.*?</style>", re.DOTALL)
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)")
DEFINITION = re.compile(r'<(abbr|dfn)\s+title="([^"]*)"\s*>(.*?)</\1>', re.DOTALL)
HTML_TAG = re.compile(
    r"</?(?:a|abbr|b|blockquote|br|button|code|details|dfn|div|em|font|i|iframe|img|kbd|p|small|"
    r"span|strong|sub|summary|sup|table|tbody|td|th|thead|tr|u)\b[^<>]*>"
)
TERMINAL_STYLE_TAG = re.compile(r"</?(?:font|span)\b[^<>]*>")
# `[ \t]` rather than `\s`: these patterns must never swallow the surrounding blank lines.
ADMONITION = re.compile(
    r"^[ \t]*/{3,}[ \t]*(?P<kind>\w+)?[ \t]*(?:\|[ \t]*(?P<label>.*))?$", re.MULTILINE
)
HEADING_ANCHOR = re.compile(r"^(#{1,6} .*?)[ \t]*\{[ \t]*#[^}\n]*\}[ \t]*$", re.MULTILINE)


def _closes(line: str, marker: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= len(marker) and set(stripped) == {marker[0]}


def _iter_lines(text: str) -> Iterator[tuple[str, bool]]:
    """Yield each line with a flag telling whether it belongs to a fenced code block."""
    marker: str | None = None
    for line in text.split("\n"):
        if marker is None:
            opening = FENCE.match(line)
            marker = opening["marker"] if opening else None
            yield line, marker is not None
        else:
            yield line, True
            if _closes(line, marker):
                marker = None


def _select_lines(code: str, ranges: str, comment: str) -> str:
    lines = code.split("\n")
    chunks = []
    for part in ranges.split(","):
        first, _, last = part.strip().partition(":")
        chunks.append("\n".join(lines[int(first) - 1 : int(last or first)]))
    return f"\n{comment}\n".join(chunks)


def _read_include(match: re.Match[str], docs_dir: Path) -> tuple[str, str]:
    """Return the included code and its language."""
    # Include paths are relative to the MkDocs project, the parent of the docs directory.
    target = (docs_dir.parent / match["path"]).resolve()
    corpus_root = docs_dir.parents[2].resolve()
    if not target.is_relative_to(corpus_root):
        raise LoadError(f"Include outside the corpus: {match['path']}")
    if not target.is_file():
        raise LoadError(f"Included file not found: {match['path']}")

    code = target.read_text(encoding="utf-8").rstrip("\n")
    language = target.suffix.lstrip(".")
    ranges = LINE_RANGES.search(match["options"] or "")
    if ranges:
        code = _select_lines(code, ranges["ranges"], "# ..." if language == "py" else "...")
    return code, language


def _clean_prose(prose: str) -> str:
    spans: list[str] = []

    def protect(match: re.Match[str]) -> str:
        spans.append(match[0])
        return f"\x00{len(spans) - 1}\x00"

    prose = INLINE_CODE.sub(protect, prose)
    prose = COMMENT_OR_STYLE.sub("", prose)
    prose = DEFINITION.sub(r"\3 (\2)", prose)
    prose = IMAGE.sub("", prose)
    prose = LINK.sub(r"\1", prose)
    prose = HTML_TAG.sub("", prose)
    prose = ADMONITION.sub(_label, prose)
    prose = HEADING_ANCHOR.sub(r"\1", prose)
    return re.sub("\x00(\\d+)\x00", lambda m: spans[int(m[1])], prose)


def _label(match: re.Match[str]) -> str:
    if not match["kind"]:
        return ""  # closing marker
    kind = match["kind"].capitalize()
    return f"{kind}: {match['label']}" if match["label"] else f"{kind}:"


def normalise(markdown: str, docs_dir: Path | None) -> str:
    """Turn MkDocs markdown into clean text.

    Without `docs_dir` (untrusted uploads), include directives are dropped: they would
    otherwise let a document read files from the server.
    """
    output: list[str] = []
    prose: list[str] = []
    marker: str | None = None
    is_terminal = False

    def flush() -> None:
        if prose:
            output.extend(_clean_prose("\n".join(prose)).split("\n"))
            prose.clear()

    for line in FRONT_MATTER.sub("", markdown).split("\n"):
        include = INCLUDE.match(line)
        if include and docs_dir is None:
            continue
        if marker is not None:
            if include:
                output.append(_read_include(include, docs_dir)[0])
            else:
                output.append(TERMINAL_STYLE_TAG.sub("", line) if is_terminal else line)
            if _closes(line, marker):
                marker = None
        elif opening := FENCE.match(line):
            flush()
            marker = opening["marker"]
            is_terminal = opening["info"].startswith("console")
            output.append(line)
        elif include:
            flush()
            code, language = _read_include(include, docs_dir)
            fence = "````" if "```" in code else "```"
            output.extend([f"{fence}{language}", *code.split("\n"), fence])
        else:
            prose.append(line)
    flush()
    return _collapse_blank_lines("\n".join(output))


def _collapse_blank_lines(text: str) -> str:
    kept: list[str] = []
    for line, in_code in _iter_lines(text):
        if not in_code:
            line = line.rstrip()
            if not line and (not kept or not kept[-1]):
                continue
        kept.append(line)
    return "\n".join(kept).strip("\n")


def split_sections(text: str) -> tuple[Section, ...]:
    """Cut the text at every heading and record the path of headings above each part."""
    starts: list[tuple[int, tuple[str, ...]]] = [(0, ())]
    stack: list[tuple[int, str]] = []
    offset = 0
    for line, in_code in _iter_lines(text):
        heading = None if in_code else HEADING.match(line)
        if heading:
            level = len(heading["marks"])
            stack = [(depth, title) for depth, title in stack if depth < level]
            stack.append((level, heading["title"].replace("`", "")))
            starts.append((offset, tuple(title for _, title in stack)))
        offset += len(line) + 1

    ends = [start for start, _ in starts[1:]] + [len(text)]
    return tuple(
        Section(heading_path=path, start=start, end=end)
        for (start, path), end in zip(starts, ends, strict=True)
        if text[start:end].strip()
    )


def load_markdown(path: Path, docs_dir: Path) -> Document:
    """Load one markdown page of the documentation rooted at `docs_dir`."""
    text = normalise(path.read_text(encoding="utf-8"), docs_dir)
    sections = split_sections(text)
    title = next((s.heading_path[0] for s in sections if s.heading_path), path.stem)
    return Document(
        doc_id=path.relative_to(docs_dir).as_posix(),
        title=title,
        text=text,
        sections=sections,
    )
