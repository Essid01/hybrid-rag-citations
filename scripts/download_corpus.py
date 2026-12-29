"""Download the corpus into data/raw/fastapi."""

import logging
from pathlib import Path

from hybrid_rag.ingestion.corpus import download_corpus

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    download_corpus(Path(__file__).parents[1] / "data" / "raw" / "fastapi")
