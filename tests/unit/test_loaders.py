from pathlib import Path

import pytest

from hybrid_rag.ingestion.loaders import load_file
from hybrid_rag.ingestion.markdown import LoadError


def minimal_pdf(pages: list[str]) -> bytes:
    """A tiny valid PDF with one line of text per page."""
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out + trailer.encode()


def load(tmp_path: Path, name: str, content: str | bytes):
    path = tmp_path / name
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    return load_file(path, root=tmp_path)


def test_plain_text(tmp_path: Path) -> None:
    document = load(tmp_path, "notes.txt", "Line one.\r\n\r\n\r\n\r\nLine two.\r\n")

    assert (document.doc_id, document.title) == ("notes.txt", "notes")
    assert document.text == "Line one.\n\nLine two."


def test_html_keeps_headings_and_code_and_drops_chrome(tmp_path: Path) -> None:
    html = (
        "<html><head><title>Guide</title><script>x()</script></head><body><nav>menu</nav>"
        "<h1>Setup</h1><p>Install <b>it</b>.</p><pre>a = 1\nb = 2</pre></body></html>"
    )

    document = load(tmp_path, "g.html", html)

    assert document.title == "Guide"
    assert document.text == "# Setup\n\nInstall it.\n\n```\na = 1\nb = 2\n```"
    assert document.sections[0].heading_path == ("Setup",)


def test_pdf_records_page_spans(tmp_path: Path) -> None:
    document = load(tmp_path, "d.pdf", minimal_pdf(["First page", "Second page"]))

    assert [(p.number, document.text[p.start : p.end]) for p in document.pages] == [
        (1, "First page"),
        (2, "Second page"),
    ]


def test_uploaded_markdown_cannot_include_files(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("TOKEN", encoding="utf-8")

    document = load(tmp_path, "u.md", "# U\n\n{* ../secret.txt *}\n\n{!secret.txt!}\n\nText.")

    assert "TOKEN" not in document.text
    assert document.text == "# U\n\nText."


def test_unsupported_and_unreadable_files(tmp_path: Path) -> None:
    with pytest.raises(LoadError):
        load(tmp_path, "a.docx", "x")
    with pytest.raises(LoadError):
        load(tmp_path, "broken.pdf", "not a pdf")
