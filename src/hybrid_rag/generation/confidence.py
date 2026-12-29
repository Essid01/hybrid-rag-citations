"""Composite confidence of an answer. Each dimension is in [0, 1] and shown separately."""

from pydantic import BaseModel

from hybrid_rag.generation.citations import Claim
from hybrid_rag.generation.verification import Citation

WEIGHTS = {"retrieval": 0.3, "citation_coverage": 0.5, "completeness": 0.2}


class Confidence(BaseModel):
    retrieval: float
    # Share of claims backed by at least one verified citation.
    citation_coverage: float
    # 1 for a full answer, 0.5 when the model lists missing information, 0 when abstaining.
    completeness: float
    overall: float


def score(
    retrieval: float, claims: list[Claim], citations: list[Citation], completeness: float
) -> Confidence:
    supported = {c.claim for c in citations if c.supported}
    coverage = sum(c.text in supported for c in claims) / len(claims) if claims else 0.0
    values = {
        "retrieval": retrieval,
        "citation_coverage": coverage,
        "completeness": completeness,
    }
    overall = sum(WEIGHTS[name] * value for name, value in values.items())
    return Confidence(**values, overall=overall)
