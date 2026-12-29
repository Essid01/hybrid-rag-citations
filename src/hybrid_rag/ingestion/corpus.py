"""Download a pinned snapshot of the FastAPI documentation."""

import hashlib
import io
import json
import logging
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)

REPOSITORY = "fastapi/fastapi"
REF = "0.170.1"
COMMIT = "3c09ba28f63082a0ff1ab44ad699596d7f4d3673"
LICENSE = "MIT"
ARCHIVE_URL = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{COMMIT}"
DOCS_PREFIX = "docs/en/docs/"
# Pages include code samples, and occasionally a source file of the library itself.
CODE_PREFIXES = ("docs_src/", "fastapi/")


class CorpusError(RuntimeError):
    """The corpus archive cannot be downloaded or is not what we expect."""


def _is_wanted(path: str) -> bool:
    if path == "LICENSE" or path.startswith(CODE_PREFIXES):
        return True
    return path.startswith(DOCS_PREFIX) and path.endswith(".md")


def extract_corpus(archive: bytes, destination: Path) -> int:
    """Extract the English docs, the code they include and the license.

    Returns the number of extracted files and writes `manifest.json` next to them.
    """
    count = 0
    documents = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            # GitHub archives wrap everything in a `<repo>-<ref>/` directory.
            path = member.name.partition("/")[2]
            if not member.isfile() or not _is_wanted(path):
                continue
            if ".." in PurePosixPath(path).parts or "\\" in path:
                raise CorpusError(f"Unsafe path in archive: {member.name}")
            content = tar.extractfile(member)
            assert content is not None  # guaranteed by member.isfile()
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.read())
            count += 1
            documents += path.startswith(DOCS_PREFIX)

    if not documents:
        raise CorpusError(f"No documentation found under {DOCS_PREFIX}")

    manifest = {
        "repository": REPOSITORY,
        "ref": REF,
        "commit": COMMIT,
        "license": LICENSE,
        "url": ARCHIVE_URL,
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "files": count,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return count


def download_corpus(destination: Path) -> int:
    """Download the pinned snapshot and extract it into `destination`."""
    logger.info("Downloading %s", ARCHIVE_URL)
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=120) as response:
            archive = response.read()
    except OSError as error:
        raise CorpusError(f"Download failed: {error}") from error
    count = extract_corpus(archive, destination)
    logger.info("Extracted %d files into %s", count, destination)
    return count
