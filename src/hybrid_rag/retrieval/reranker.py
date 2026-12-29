"""Rerankers score each (query, passage) pair. Scores are in [0, 1]."""

import re
from typing import Protocol

import numpy as np


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Local cross-encoder: reads query and passage together."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # slow import

        self.name = model_name
        self._model = CrossEncoder(model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        import torch

        # Ask for raw logits and squash them here, whatever the library's default is.
        logits = self._model.predict(
            [(query, text) for text in texts],
            activation_fn=torch.nn.Identity(),
            show_progress_bar=False,
        )
        return (1 / (1 + np.exp(-np.asarray(logits, dtype=np.float64)))).tolist()


class OverlapReranker:
    """Share of query words present in the passage. For tests and offline runs."""

    name = "overlap-test-reranker"

    def score(self, query: str, texts: list[str]) -> list[float]:
        words = set(re.findall(r"\w+", query.lower()))
        return [
            len(words & set(re.findall(r"\w+", text.lower()))) / max(len(words), 1)
            for text in texts
        ]
