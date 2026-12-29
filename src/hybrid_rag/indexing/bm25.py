"""Lexical search with BM25."""

import re

import numpy as np
from rank_bm25 import BM25Okapi

WORD = re.compile(r"\w+")
CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b|_)|[A-Z]?[a-z]+|\d+")


def tokenize(text: str) -> list[str]:
    """Lower-cased words; identifiers are kept whole and also split into their parts."""
    tokens = []
    for word in WORD.findall(text):
        tokens.append(word.lower())
        parts = [part.lower() for part in CAMEL_PART.findall(word)]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


class BM25Index:
    def __init__(self, entries: list[tuple[str, str]]) -> None:
        """`entries` are `(chunk_id, text)` pairs."""
        self.ids = [chunk_id for chunk_id, _ in entries]
        corpus = [tokenize(text) for _, text in entries]
        self._terms = [set(tokens) for tokens in corpus]
        self._model = BM25Okapi(corpus) if entries else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        terms = set(tokenize(query))
        if self._model is None or not terms:
            return []
        scores = self._model.get_scores(list(terms))
        order = np.argsort(-scores, kind="stable")
        hits = [(self.ids[i], float(scores[i])) for i in order if terms & self._terms[i]]
        return hits[:k]
