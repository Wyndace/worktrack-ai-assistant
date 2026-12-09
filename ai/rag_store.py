"""Incremental vector index over already-authorized document chunks.

This module does not read repositories or decide whether text contains secrets.
Its caller must enforce the project's document-selection policy before indexing.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class Chunk:
    source: str
    number: int
    text: str

    @property
    def id(self) -> str:
        source_id = hashlib.sha256(self.source.encode("utf-8")).hexdigest()
        return f"{source_id}:{self.number}"


def _vectors(embedder: Embedder, texts: list[str]) -> list[list[float]]:
    vectors = embedder.embed(texts)
    if len(vectors) != len(texts):
        raise ValueError("embedding count does not match document count")
    dimension = len(vectors[0]) if vectors else 0
    if not dimension or any(
        len(vector) != dimension
        or not all(math.isfinite(x) for x in vector)
        or not any(x != 0 for x in vector)
        for vector in vectors
    ):
        raise ValueError("invalid or inconsistent embedding vectors")
    return vectors


def update_index(
    collection: Any,
    chunks: list[Chunk],
    embedder: Embedder,
    *,
    embedder_id: str,
    allow_empty: bool = False,
) -> dict[str, int]:
    """Upsert changed chunks and delete stale IDs after successful embedding.

    This is not transactional across the upsert and delete calls. The caller must
    never pass a partial source listing as a complete snapshot.
    """
    if not embedder_id or any(
        not c.source or c.number < 0 or not c.text for c in chunks
    ):
        raise ValueError("invalid source, chunk, or embedding identity")
    if not chunks and not allow_empty:
        raise ValueError("empty snapshot requires explicit authorization")
    ids = [chunk.id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate source/chunk identity")
    stored = collection.get(include=["metadatas"])
    previous = dict(zip(stored["ids"], stored["metadatas"], strict=True))
    digests = {c.id: hashlib.sha256(c.text.encode("utf-8")).hexdigest() for c in chunks}
    changed = [
        c
        for c in chunks
        if (previous.get(c.id) or {}).get("content_sha256") != digests[c.id]
        or (previous.get(c.id) or {}).get("embedder_id") != embedder_id
    ]
    if changed:
        embeddings = _vectors(embedder, [c.text for c in changed])
        collection.upsert(
            ids=[c.id for c in changed],
            documents=[c.text for c in changed],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": c.source,
                    "chunk": c.number,
                    "content_sha256": digests[c.id],
                    "embedder_id": embedder_id,
                }
                for c in changed
            ],
        )
    stale = sorted(set(stored["ids"]) - set(ids))
    if stale:
        collection.delete(ids=stale)
    return {"total": len(chunks), "updated": len(changed), "deleted": len(stale)}


def search_index(
    collection: Any,
    embedder: Embedder,
    query: str,
    *,
    embedder_id: str,
    limit: int = 5,
    max_distance: float | None = None,
) -> list[dict[str, Any]]:
    """Return source-tagged hits; a calibrated distance limit can filter weak hits."""
    if not query.strip() or not embedder_id or not 1 <= limit <= 20:
        raise ValueError("query must be nonempty and limit must be 1..20")
    if max_distance is not None and (
        not math.isfinite(max_distance) or max_distance < 0
    ):
        raise ValueError("invalid distance threshold")
    count = collection.count()
    if count == 0:
        return []
    result = collection.query(
        query_embeddings=_vectors(embedder, [query]),
        n_results=min(limit, count),
        include=["documents", "metadatas", "distances"],
    )
    documents = result["documents"][0]
    metadata = result["metadatas"][0]
    distances = result["distances"][0]
    if len(documents) != len(metadata) or len(documents) != len(distances):
        raise ValueError("inconsistent vector store response")
    if any(not m or m.get("embedder_id") != embedder_id for m in metadata):
        raise ValueError("embedding identity differs from indexed documents")
    return [
        {"source": m["source"], "chunk": m["chunk"], "text": text, "distance": distance}
        for text, m, distance in zip(documents, metadata, distances, strict=True)
        if max_distance is None or distance <= max_distance
    ]
