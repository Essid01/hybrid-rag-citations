from pathlib import Path

import pytest

from hybrid_rag.ingestion.markdown import LoadError, iter_pages, load_markdown


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A raw corpus with the same layout as the downloaded FastAPI repository."""
    (tmp_path / "docs/en/docs/tutorial").mkdir(parents=True)
    (tmp_path / "docs_src/app").mkdir(parents=True)
    code = "import a\n\napp = make()\n\n# not a heading\ndef read():\n    return 1\n"
    (tmp_path / "docs_src/app/main.py").write_text(code, encoding="utf-8")
    return tmp_path


def load(corpus: Path, markdown: str):
    path = corpus / "docs/en/docs/tutorial/page.md"
    path.write_text(markdown, encoding="utf-8")
    return load_markdown(path, docs_dir=corpus / "docs/en/docs")


def test_doc_id_is_relative_and_title_is_the_first_heading(corpus: Path) -> None:
    document = load(corpus, "# Request Body { #request-body }\n\nText.\n")

    assert document.doc_id == "tutorial/page.md"
    assert document.title == "Request Body"
    assert document.text == "# Request Body\n\nText."


def test_title_falls_back_to_the_file_name(corpus: Path) -> None:
    assert load(corpus, "No heading here.").title == "page"


def test_front_matter_comments_and_images_are_removed(corpus: Path) -> None:
    markdown = (
        '---\nhide:\n  - nav\n---\n<!-- hidden -->\n# T\n\n<img src="a.png">\n![x](b.png)\nText.'
    )

    assert load(corpus, markdown).text == "# T\n\nText."


def test_links_and_html_tags_keep_their_text(corpus: Path) -> None:
    markdown = (
        "See [the docs](../a.md#x) and <strong>this</strong>, "
        'an <abbr title="Application Programming Interface">API</abbr>.'
    )

    assert load(corpus, markdown).text == (
        "See the docs and this, an API (Application Programming Interface)."
    )


def test_code_is_left_untouched(corpus: Path) -> None:
    markdown = "Use `<div>` or `list[int](x)`.\n\n```html\n<div>[a](b)</div>\n```"

    assert load(corpus, markdown).text == markdown


def test_styling_tags_are_removed_from_terminal_blocks(corpus: Path) -> None:
    markdown = (
        '<div class="termy">\n\n```console\n$ <font color="#fff">fastapi dev</font>\n```\n\n</div>'
    )

    assert load(corpus, markdown).text == "```console\n$ fastapi dev\n```"


def test_admonitions_and_tabs_become_plain_labels(corpus: Path) -> None:
    markdown = "/// note | Technical Details\nBody.\n///\n\n//// tab | Python\nCode.\n////"

    assert load(corpus, markdown).text == "Note: Technical Details\nBody.\n\nTab: Python\nCode."


def test_included_code_is_inlined(corpus: Path) -> None:
    text = load(corpus, "{* ../../docs_src/app/main.py hl[1] *}").text

    assert text.startswith("```py\nimport a\n")
    assert "return 1" in text


def test_include_keeps_only_the_requested_lines(corpus: Path) -> None:
    text = load(corpus, "{* ../../docs_src/app/main.py ln[1:1, 6:7] hl[1] *}").text

    assert text == "```py\nimport a\n# ...\ndef read():\n    return 1\n```"


def test_legacy_include_syntax_is_supported(corpus: Path) -> None:
    assert "app = make()" in load(corpus, "{!> ../../docs_src/app/main.py!}").text


def test_missing_include_is_an_error(corpus: Path) -> None:
    with pytest.raises(LoadError, match=r"nope\.py"):
        load(corpus, "{* ../../docs_src/nope.py *}")


def test_include_outside_the_corpus_is_an_error(corpus: Path) -> None:
    with pytest.raises(LoadError):
        load(corpus, "{* ../../../../outside.py *}")


def test_sections_carry_their_heading_path_and_span(corpus: Path) -> None:
    markdown = "Intro.\n\n# A\n\none\n\n## B\n\ntwo\n\n## C\n\nthree\n\n# D\n\nfour"

    document = load(corpus, markdown)

    assert [
        (s.heading_path, document.text[s.start : s.end].strip()) for s in document.sections
    ] == [
        ((), "Intro."),
        (("A",), "# A\n\none"),
        (("A", "B"), "## B\n\ntwo"),
        (("A", "C"), "## C\n\nthree"),
        (("D",), "# D\n\nfour"),
    ]


def test_comments_in_code_are_not_headings(corpus: Path) -> None:
    document = load(corpus, "# A\n\n{* ../../docs_src/app/main.py *}")

    assert [s.heading_path for s in document.sections] == [("A",)]


def test_legacy_include_inside_a_fence_is_not_fenced_twice(corpus: Path) -> None:
    text = load(corpus, "```Python\n{!../../docs_src/app/main.py!}\n```").text

    assert text.startswith("```Python\nimport a\n")
    assert text.count("```") == 2


def test_noise_and_generated_pages_are_skipped(tmp_path: Path) -> None:
    for name in ["index.md", "release-notes.md", "reference/fastapi.md", "tutorial/body.md"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("# T", encoding="utf-8")

    pages = [p.relative_to(tmp_path).as_posix() for p in iter_pages(tmp_path)]

    assert pages == ["index.md", "tutorial/body.md"]
