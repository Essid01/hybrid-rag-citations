"""Ask a judge model whether each cited source supports its claim."""

from pydantic import BaseModel

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.generation.citations import Claim
from hybrid_rag.generation.prompts import VERIFY_SYSTEM, verify_prompt
from hybrid_rag.llm.client import LLMClient, Usage


class Verdict(BaseModel):
    reason: str
    supported: bool


class Citation(BaseModel):
    claim: str
    number: int
    chunk_id: str | None
    supported: bool
    reason: str


def verify_citations(
    claims: list[Claim], chunks: list[Chunk], llm: LLMClient, model: str
) -> tuple[list[Citation], Usage]:
    """One judgement per (claim, citation) pair. Numbers without a source are unsupported."""
    citations = []
    usage = Usage()
    for claim in claims:
        for number in claim.citations:
            if not 1 <= number <= len(chunks):
                citations.append(
                    Citation(
                        claim=claim.text,
                        number=number,
                        chunk_id=None,
                        supported=False,
                        reason="There is no source with this number.",
                    )
                )
                continue
            chunk = chunks[number - 1]
            verdict, cost = llm.structured(
                Verdict,
                system=VERIFY_SYSTEM,
                prompt=verify_prompt(claim.text, chunk),
                model=model,
            )
            usage += cost
            citations.append(
                Citation(
                    claim=claim.text,
                    number=number,
                    chunk_id=chunk.chunk_id,
                    supported=verdict.supported,
                    reason=verdict.reason,
                )
            )
    return citations, usage
