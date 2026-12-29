"""Split an answer into claims and read the citation numbers of each."""

import re

from pydantic import BaseModel

CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE = re.compile(r"`[^`\n]*`")
# `[1]` or `[1, 2]`, not preceded by a word character (which would be indexing syntax).
MARKER = re.compile(r"(?<![\w\]])((?:\[\d+(?:\s*,\s*\d+)*\])+)")
SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s*(?:\[\d+(?:\s*,\s*\d+)*\])+)?(?=\s|$)")
LIST_PREFIX = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


class Claim(BaseModel):
    text: str
    citations: list[int]


def _sentences(line: str) -> list[str]:
    sentences = []
    position = 0
    for match in SENTENCE_END.finditer(line):
        sentences.append(line[position : match.end()])
        position = match.end()
    return [*sentences, line[position:]]


def parse_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    for line in CODE_BLOCK.sub("", answer).split("\n"):
        line = LIST_PREFIX.sub("", line)
        if line.lstrip().startswith("#"):
            continue
        # Hide inline code so that its brackets and dots are not interpreted.
        spans: list[str] = []
        masked = INLINE_CODE.sub(
            lambda m, spans=spans: spans.append(m[0]) or f"\x00{len(spans) - 1}\x00", line
        )
        for sentence in _sentences(masked):
            numbers = [
                int(n) for group in MARKER.findall(sentence) for n in re.findall(r"\d+", group)
            ]
            text = re.sub(r"\s+([.,;:!?])", r"\1", MARKER.sub("", sentence)).strip()
            text = re.sub(r",(?=[.!?]$)", "", text)
            text = re.sub("\x00(\\d+)\x00", lambda m, spans=spans: spans[int(m[1])], text)
            if not re.search(r"\w", text):
                if claims and numbers:
                    claims[-1].citations += numbers
                continue
            claims.append(Claim(text=text, citations=list(dict.fromkeys(numbers))))
    return claims
