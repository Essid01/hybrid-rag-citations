import io
import json
import tarfile
from pathlib import Path

import pytest

from hybrid_rag.ingestion.corpus import CorpusError, extract_corpus


def make_archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            data = content.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


FILES = {
    "fastapi-1/LICENSE": "MIT",
    "fastapi-1/README.md": "not part of the corpus",
    "fastapi-1/docs/en/docs/index.md": "# Home",
    "fastapi-1/docs/en/docs/img/logo.png": "binary",
    "fastapi-1/docs/fr/docs/index.md": "# Accueil",
    "fastapi-1/docs_src/app/main.py": "app = 1",
    "fastapi-1/fastapi/openapi/docs.py": "library source included by a page",
}


def test_keeps_only_english_docs_code_samples_and_license(tmp_path: Path) -> None:
    extract_corpus(make_archive(FILES), tmp_path)

    extracted = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert extracted == {
        "LICENSE",
        "docs/en/docs/index.md",
        "docs_src/app/main.py",
        "fastapi/openapi/docs.py",
        "manifest.json",
    }


def test_manifest_records_provenance(tmp_path: Path) -> None:
    extract_corpus(make_archive(FILES), tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"] == "MIT"
    assert manifest["ref"] == "0.170.1"
    assert manifest["files"] == 4
    assert len(manifest["archive_sha256"]) == 64


def test_rejects_paths_escaping_the_destination(tmp_path: Path) -> None:
    archive = make_archive({"fastapi-1/docs_src/../../evil.py": "x"})

    with pytest.raises(CorpusError):
        extract_corpus(archive, tmp_path / "raw")

    assert not (tmp_path / "evil.py").exists()


def test_fails_when_the_archive_holds_no_documentation(tmp_path: Path) -> None:
    with pytest.raises(CorpusError):
        extract_corpus(make_archive({"fastapi-1/README.md": "x"}), tmp_path)
