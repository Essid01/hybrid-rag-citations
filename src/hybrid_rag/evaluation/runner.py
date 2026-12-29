"""Run the evaluation suite over chunking strategies and retrieval modes."""

import logging
from statistics import mean

from hybrid_rag.chunking.models import Span
from hybrid_rag.chunking.strategies import Strategy
from hybrid_rag.evaluation import judges, metrics
from hybrid_rag.evaluation.dataset import Question
from hybrid_rag.generation.pipeline import AnswerResult, RagPipeline
from hybrid_rag.generation.prompts import build_context
from hybrid_rag.llm.client import LLMClient, LLMError, Usage
from hybrid_rag.retrieval.retriever import Mode
from hybrid_rag.service import RagService

logger = logging.getLogger(__name__)

KS = (1, 3, 5, 10)
RETRIEVAL_CONFIGS: tuple[tuple[Mode, bool], ...] = (
    ("dense", False),
    ("bm25", False),
    ("hybrid", False),
    ("hybrid", True),
)


def _average(values: list[float]) -> float | None:
    return mean(values) if values else None


def evaluate_retrieval(
    service: RagService,
    questions: list[Question],
    passages: dict[str, list[Span]],
    strategy: Strategy,
    mode: Mode,
    rerank: bool,
) -> dict:
    retriever = service.retriever(strategy, final_k=max(KS))
    rows = []
    for q in (q for q in questions if q.answerable):
        ranked = [r.chunk for r in retriever.retrieve(q.question, mode, rerank).results]
        targets = passages[q.id]
        rows.append(
            {
                "id": q.id,
                "category": q.category,
                **{f"recall@{k}": metrics.recall_at_k(ranked, targets, k) for k in KS},
                "mrr": metrics.reciprocal_rank(ranked, targets),
            }
        )
    names = [f"recall@{k}" for k in KS] + ["mrr"]
    return {
        "strategy": strategy,
        "mode": mode,
        "rerank": rerank,
        "questions": len(rows),
        "metrics": {name: _average([row[name] for row in rows]) for name in names},
        "per_question": rows,
    }


def calibrate_threshold(
    service: RagService, questions: list[Question], strategy: Strategy
) -> dict | None:
    """Threshold on retrieval confidence that best separates the two kinds of questions."""
    retriever = service.retriever(strategy)
    scores = [(retriever.retrieve(q.question).confidence, q.answerable) for q in questions]
    answerable = [s for s, ok in scores if ok]
    unanswerable = [s for s, ok in scores if not ok]
    if not answerable or not unanswerable:
        return None

    def balanced_accuracy(threshold: float) -> float:
        kept = mean(s >= threshold for s in answerable)
        refused = mean(s < threshold for s in unanswerable)
        return (kept + refused) / 2

    best = max(sorted({0.0, *(s for s, _ in scores)}), key=balanced_accuracy)
    return {
        "current_threshold": service.settings.abstention_threshold,
        "suggested_threshold": best,
        "balanced_accuracy": balanced_accuracy(best),
    }


def _judge(llm: LLMClient, model: str, system: str, prompt: str) -> tuple[bool, str, Usage]:
    verdict, usage = llm.structured(judges.Judgement, system=system, prompt=prompt, model=model)
    return verdict.passed, verdict.reason, usage


def _evaluate_answer(q: Question, result: AnswerResult, llm: LLMClient, judge_model: str) -> dict:
    refused = result.status == "abstained"
    row: dict = {
        "id": q.id,
        "category": q.category,
        "refused": refused,
        "retrieval_confidence": result.confidence.retrieval,
        "answer": result.answer,
        "citations": len(result.citations),
        "supported_citations": sum(c.supported for c in result.citations),
        "citation_coverage": None if refused else result.confidence.citation_coverage,
        "correct": None,
        "faithful": None,
    }
    usage = result.usage
    if q.answerable and refused:
        row["correct"] = False
    elif q.answerable:
        row["correct"], row["correct_reason"], cost = _judge(
            llm,
            judge_model,
            judges.CORRECTNESS_SYSTEM,
            judges.correctness_prompt(q.question, q.reference_answer or "", result.answer),
        )
        usage += cost
    if not refused:
        context = build_context([r.chunk for r in result.trace.results])
        row["faithful"], row["faithful_reason"], cost = _judge(
            llm,
            judge_model,
            judges.FAITHFULNESS_SYSTEM,
            judges.faithfulness_prompt(context, result.answer),
        )
        usage += cost
    row["usage"] = usage.model_dump()
    return row


def summarise_generation(rows: list[dict]) -> dict:
    """Aggregate per-question results. Questions that failed are counted, never ignored."""
    done = [r for r in rows if "error" not in r]
    answerable = [r for r in done if r["category"] != "unanswerable"]
    unanswerable = [r for r in done if r["category"] == "unanswerable"]
    answered = [r for r in done if not r["refused"]]
    citations = sum(r["citations"] for r in answered)
    calls = [r["usage"]["calls"] + r["usage"]["cached_calls"] for r in done]
    return {
        "errors": len(rows) - len(done),
        "answer_accuracy": _average([float(r["correct"]) for r in answerable]),
        "faithfulness": _average([float(r["faithful"]) for r in answered]),
        "citation_precision": (
            sum(r["supported_citations"] for r in answered) / citations if citations else None
        ),
        "citation_coverage": _average([r["citation_coverage"] for r in answered]),
        "correct_refusal_rate": _average([float(r["refused"]) for r in unanswerable]),
        "false_refusal_rate": _average([float(r["refused"]) for r in answerable]),
        "llm_calls_per_question": _average(calls),
        "input_tokens_per_question": _average([r["usage"]["input_tokens"] for r in done]),
        "output_tokens_per_question": _average([r["usage"]["output_tokens"] for r in done]),
    }


def evaluate_generation(
    pipeline: RagPipeline,
    llm: LLMClient,
    judge_model: str,
    questions: list[Question],
    mode: Mode,
) -> dict:
    rows = []
    for number, q in enumerate(questions, start=1):
        logger.info("Question %d/%d %s (%s)", number, len(questions), q.id, mode)
        try:
            result = pipeline.ask(q.question, mode=mode)
            rows.append(_evaluate_answer(q, result, llm, judge_model))
        except LLMError as error:
            logger.error("%s failed: %s", q.id, error)
            rows.append({"id": q.id, "category": q.category, "error": str(error)})
    return {"mode": mode, "metrics": summarise_generation(rows), "per_question": rows}
