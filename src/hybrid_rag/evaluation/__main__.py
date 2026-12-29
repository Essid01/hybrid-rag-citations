"""Command line of the evaluation suite: validate, sections, run."""

import argparse
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from hybrid_rag.chunking.strategies import STRATEGIES
from hybrid_rag.evaluation import runner
from hybrid_rag.evaluation.dataset import DatasetError, load_dataset, resolve
from hybrid_rag.evaluation.report import render
from hybrid_rag.ingestion.corpus import COMMIT
from hybrid_rag.service import RagService


def _run(service: RagService, args: argparse.Namespace, questions, passages) -> dict:
    s = service.settings
    metadata = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions": len(questions),
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest()[:12],
        "corpus_commit": COMMIT[:12],
        "embedding_model": s.embedding_model,
        "reranker": service.reranker.name,
        "weights_dense_bm25": f"{s.dense_weight}/{s.sparse_weight}",
        "llm_model": None if args.retrieval_only else s.llm_model,
        "judge_model": None if args.retrieval_only else s.judge_model,
    }
    for strategy in args.strategies:
        service.ingest(strategy)
    report: dict = {
        "metadata": metadata,
        "retrieval": [
            runner.evaluate_retrieval(service, questions, passages, strategy, mode, rerank)
            for strategy in args.strategies
            for mode, rerank in runner.RETRIEVAL_CONFIGS
        ],
        "calibration": runner.calibrate_threshold(service, questions, s.chunking_strategy),
    }
    if not args.retrieval_only:
        # Three chunking strategies in hybrid mode, then dense and BM25 on the default one.
        runs = [(strategy, "hybrid") for strategy in args.strategies]
        runs += [(s.chunking_strategy, "dense"), (s.chunking_strategy, "bm25")]
        report["generation"] = []
        for strategy, mode in runs:
            pipeline = service.pipeline(strategy)
            result = runner.evaluate_generation(
                pipeline, service.llm, s.judge_model, questions, mode
            )
            report["generation"].append({"strategy": strategy, **result})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="hybrid_rag.evaluation")
    parser.add_argument("command", choices=["validate", "sections", "run"])
    parser.add_argument("doc", nargs="?", help="document for `sections`")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.yaml"))
    parser.add_argument("--output", type=Path, default=Path("eval/reports"))
    parser.add_argument("--retrieval-only", action="store_true", help="no LLM calls")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "sentence_transformers", "hybrid_rag.indexing.dedup"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    sys.stdout.reconfigure(encoding="utf-8")
    service = RagService()
    documents = {d.doc_id: d for d in service.load_documents()}

    if args.command == "sections":
        document = documents.get(args.doc or "")
        if document is None:
            sys.exit(f"Unknown document. Examples: {', '.join(list(documents)[:5])}")
        for section in document.sections:
            print(" > ".join(section.heading_path) or "(introduction)")
        return

    try:
        questions = load_dataset(args.questions)
        passages = {q.id: resolve(q, documents) for q in questions}
    except DatasetError as error:
        sys.exit(str(error))
    counts = {c: sum(q.category == c for q in questions) for c in {q.category for q in questions}}
    print(f"{len(questions)} valid questions: {counts}")
    if args.command == "validate":
        return

    if not args.retrieval_only and not (
        service.settings.llm_model and service.settings.judge_model
    ):
        sys.exit("Set LLM_MODEL and JUDGE_MODEL, or use --retrieval-only.")
    report = _run(service, args, questions, passages)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "report.md").write_text(render(report), encoding="utf-8")
    print(f"Report written to {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
