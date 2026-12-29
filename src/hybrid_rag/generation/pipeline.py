"""Question in, grounded answer with verified citations out, or a structured refusal."""

import logging
from typing import Literal

from pydantic import BaseModel

from hybrid_rag.generation import confidence as scoring
from hybrid_rag.generation.citations import parse_claims
from hybrid_rag.generation.prompts import ANSWER_SYSTEM, answer_prompt
from hybrid_rag.generation.verification import Citation, verify_citations
from hybrid_rag.llm.client import LLMClient, Usage
from hybrid_rag.retrieval.retriever import Mode, Retriever, Trace

logger = logging.getLogger(__name__)


class GeneratedAnswer(BaseModel):
    context_sufficient: bool
    answer: str
    missing_information: list[str]


class Source(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None
    text: str


class AnswerResult(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citations: list[Citation]
    confidence: scoring.Confidence
    sources: list[Source]
    # Filled when information is lacking.
    missing: list[str]
    documents_to_check: list[str]
    usage: Usage
    trace: Trace


class RagPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        *,
        model: str,
        judge_model: str,
        threshold: float,
    ) -> None:
        self.retriever = retriever
        self._llm = llm
        self._model = model
        self._judge_model = judge_model
        self._threshold = threshold

    def ask(self, question: str, mode: Mode = "hybrid", rerank: bool = True) -> AnswerResult:
        trace = self.retriever.retrieve(question, mode=mode, rerank=rerank)
        chunks = [r.chunk for r in trace.results]
        sources = [
            Source(
                number=number,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                section=" > ".join(chunk.heading_path),
                page=chunk.page,
                text=chunk.text,
            )
            for number, chunk in enumerate(chunks, start=1)
        ]
        if not chunks or trace.confidence < self._threshold:
            logger.info("Abstaining, retrieval confidence %.3f", trace.confidence)
            missing = ["No passage of the corpus is relevant enough to answer this question."]
            return self._abstain(trace, sources, missing, Usage())

        generated, usage = self._llm.structured(
            GeneratedAnswer,
            system=ANSWER_SYSTEM,
            prompt=answer_prompt(question, chunks),
            model=self._model,
        )
        if not generated.context_sufficient or not generated.answer.strip():
            missing = generated.missing_information or ["The sources do not answer this."]
            return self._abstain(trace, sources, missing, usage)

        claims = parse_claims(generated.answer)
        citations, cost = verify_citations(claims, chunks, self._llm, self._judge_model)
        completeness = 0.5 if generated.missing_information else 1.0
        return AnswerResult(
            status="answered",
            answer=generated.answer,
            citations=citations,
            confidence=scoring.score(trace.confidence, claims, citations, completeness),
            sources=sources,
            missing=generated.missing_information,
            documents_to_check=[],
            usage=usage + cost,
            trace=trace,
        )

    def _abstain(
        self, trace: Trace, sources: list[Source], missing: list[str], usage: Usage
    ) -> AnswerResult:
        documents = list(dict.fromkeys(s.doc_id for s in sources))[:3]
        closest = ", ".join(documents) or "nothing"
        return AnswerResult(
            status="abstained",
            answer=f"I don't know: the documentation does not answer this. Closest: {closest}.",
            citations=[],
            confidence=scoring.score(trace.confidence, [], [], 0.0),
            sources=sources,
            missing=missing,
            documents_to_check=documents,
            usage=usage,
            trace=trace,
        )
