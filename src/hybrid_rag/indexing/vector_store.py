"""Dense index behind a common interface, implemented with Qdrant."""

import uuid
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient, models


class VectorStore(Protocol):
    def reset(self, dimension: int) -> None: ...

    def add(self, ids: list[str], vectors: np.ndarray, payloads: list[dict]) -> None: ...

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]: ...

    def ids(self) -> set[str]: ...


class QdrantVectorStore:
    """One Qdrant collection, on a server or embedded (local directory or memory)."""

    BATCH = 256

    def __init__(self, client: QdrantClient, collection: str) -> None:
        self._client = client
        self.collection = collection

    @classmethod
    def in_memory(cls, collection: str) -> "QdrantVectorStore":
        return cls(QdrantClient(":memory:"), collection)

    @staticmethod
    def make_client(url: str | None, path: Path) -> QdrantClient:
        return QdrantClient(url=url) if url else QdrantClient(path=str(path))

    def reset(self, dimension: int) -> None:
        if self._client.collection_exists(self.collection):
            self._client.delete_collection(self.collection)
        self._client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )

    def add(self, ids: list[str], vectors: np.ndarray, payloads: list[dict]) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)),
                vector=vector.tolist(),
                payload={**payload, "chunk_id": chunk_id},
            )
            for chunk_id, vector, payload in zip(ids, vectors, payloads, strict=True)
        ]
        for i in range(0, len(points), self.BATCH):
            self._client.upsert(self.collection, points[i : i + self.BATCH])

    def search(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        response = self._client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=True
        )
        return [(point.payload["chunk_id"], point.score) for point in response.points]

    def ids(self) -> set[str]:
        if not self._client.collection_exists(self.collection):
            return set()
        found: set[str] = set()
        offset = None
        while True:
            points, offset = self._client.scroll(
                self.collection, limit=self.BATCH, offset=offset, with_payload=True
            )
            found.update(point.payload["chunk_id"] for point in points)
            if offset is None:
                return found
