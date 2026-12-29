"""Command line: download, ingest, search, ask."""

import argparse
import logging
import sys

from hybrid_rag.chunking.strategies import STRATEGIES
from hybrid_rag.ingestion.corpus import download_corpus
from hybrid_rag.service import RagService


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybrid_rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="download the pinned corpus")
    ingest = commands.add_parser("ingest", help="chunk, embed and index the corpus")
    ingest.add_argument("--strategy", choices=[*STRATEGIES, "all"], default=None)
    ingest.add_argument("--if-missing", action="store_true", help="skip existing indexes")
    for name, help_text in (("search", "retrieval only"), ("ask", "answer with citations")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("question")
        command.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
        command.add_argument("--strategy", choices=STRATEGIES, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    service = RagService()

    if args.command == "download":
        download_corpus(service.settings.data_dir / "raw" / "fastapi")
    elif args.command == "ingest":
        chosen = args.strategy or service.settings.chunking_strategy
        for strategy in STRATEGIES if chosen == "all" else [chosen]:
            summary = service.settings.data_dir / "index" / strategy / "summary.json"
            if not (args.if_missing and summary.is_file()):
                print(service.ingest(strategy))
    elif args.command == "search":
        trace = service.retriever(args.strategy).retrieve(args.question, mode=args.mode)
        print(f"retrieval confidence: {trace.confidence:.3f}")
        for r in trace.results:
            print(
                f"{r.rank}. {r.score:.3f}  dense={r.dense_rank} bm25={r.sparse_rank}  "
                f"{r.chunk.chunk_id}  {' > '.join(r.chunk.heading_path)}"
            )
    else:
        result = service.pipeline(args.strategy).ask(args.question, mode=args.mode)
        print(result.answer, f"\nconfidence: {result.confidence.overall:.2f}")
        for source in result.sources:
            print(f"[{source.number}] {source.doc_id} > {source.section}")
        for citation in result.citations:
            if not citation.supported:
                print(f"UNSUPPORTED [{citation.number}] {citation.claim}")


if __name__ == "__main__":
    main()
