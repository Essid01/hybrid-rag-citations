"""Text embeddings behind a common interface. All vectors are L2-normalised."""

import re
import zlib
from typing import Protocol

import numpy as np

from hybrid_rag.cache import DiskCache, cache_key

# BGE models expect this instruction in front of queries, not of passages.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local open-source model."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # slow import

        self.name = model_name
        self._model = SentenceTransformer(model_name)
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def embed_query(self, text: str) -> np.ndarray:
        prefix = BGE_QUERY_PREFIX if "bge" in self.name.lower() else ""
        return self.embed_documents([prefix + text])[0]


class HashEmbedder:
    """Deterministic bag-of-words vectors, for tests and offline runs. Not semantic."""

    name = "hash-test-embedder"
    dimension = 256

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class CachedEmbedder:
    """Reuse vectors of texts already embedded with the same model."""

    def __init__(self, inner: Embedder, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache
        self.name = inner.name
        self.dimension = inner.dimension

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        keys = [cache_key(kind="embedding", model=self.name, text=text) for text in texts]
        cached = [self._cache.get(key) for key in keys]
        missing = [i for i, value in enumerate(cached) if value is None]
        if missing:
            fresh = self._inner.embed_documents([texts[i] for i in missing])
            for i, vector in zip(missing, fresh, strict=True):
                cached[i] = vector.astype(np.float32).tobytes()
                self._cache.set(keys[i], cached[i])
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([np.frombuffer(value, dtype=np.float32) for value in cached])

    def embed_query(self, text: str) -> np.ndarray:
        return self._inner.embed_query(text)
