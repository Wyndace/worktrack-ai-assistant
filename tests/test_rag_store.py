"""Incremental vector store tests use fake embeddings and no LLM."""

from uuid import uuid4

import chromadb
import pytest

from ai.rag_store import Chunk, IndexUpdateError, search_index, update_index

pytestmark = pytest.mark.disable_socket


class FakeEmbedder:
    dimensions = 2

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[1.0, 0.1] if "docker" in t.lower() else [0.1, 1.0] for t in texts]


@pytest.fixture
def collection(monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    return chromadb.EphemeralClient().create_collection(
        name=f"worktrack-{uuid4().hex}", metadata={"hnsw:space": "cosine"}
    )


def test_incremental_upsert_removes_stale_and_reembeds_changed(collection):
    embedder = FakeEmbedder()
    initial = [
        Chunk("README.md", 0, "docker compose"),
        Chunk("api.md", 0, "api schema"),
    ]
    assert update_index(collection, initial, embedder, embedder_id="fake-v1") == {
        "total": 2,
        "updated": 2,
        "deleted": 0,
    }
    assert (
        update_index(collection, initial, embedder, embedder_id="fake-v1")["updated"]
        == 0
    )
    assert len(embedder.calls) == 1
    updated = [Chunk("README.md", 0, "docker container")]
    assert update_index(collection, updated, embedder, embedder_id="fake-v1") == {
        "total": 1,
        "updated": 1,
        "deleted": 1,
    }
    assert (
        update_index(collection, updated, embedder, embedder_id="fake-v2")["updated"]
        == 1
    )


def test_search_provides_sources_and_threshold(collection):
    embedder = FakeEmbedder()
    update_index(
        collection,
        [Chunk("README.md", 0, "docker compose")],
        embedder,
        embedder_id="v1",
    )
    hit = search_index(
        collection, embedder, "docker", embedder_id="v1", max_distance=0.1
    )
    assert hit[0]["source"] == "README.md" and hit[0]["chunk"] == 0
    assert (
        search_index(collection, embedder, "api", embedder_id="v1", max_distance=0.1)
        == []
    )
    with pytest.raises(ValueError, match="identity"):
        search_index(collection, embedder, "docker", embedder_id="v2")


def test_failed_delete_is_reported_and_next_complete_update_repairs(collection):
    embedder = FakeEmbedder()
    update_index(collection, [Chunk("old.md", 0, "old")], embedder, embedder_id="v1")

    class FailDeleteOnce:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.failed = False

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

        def delete(self, **kwargs):
            if not self.failed:
                self.failed = True
                raise RuntimeError("synthetic delete failure")
            return self.wrapped.delete(**kwargs)

    target = FailDeleteOnce(collection)
    desired = [Chunk("new.md", 0, "new")]
    with pytest.raises(IndexUpdateError, match="complete verified snapshot"):
        update_index(target, desired, embedder, embedder_id="v1")
    assert collection.count() == 2
    assert update_index(target, desired, embedder, embedder_id="v1")["deleted"] == 1
    assert collection.count() == 1


def test_rejects_empty_or_failed_embeddings_without_deleting_old_index(collection):
    embedder = FakeEmbedder()
    original = [Chunk("README.md", 0, "docker compose")]
    update_index(collection, original, embedder, embedder_id="v1")
    with pytest.raises(ValueError, match="empty snapshot"):
        update_index(collection, [], embedder, embedder_id="v1")

    class Broken:
        dimensions = 2

        def embed(self, texts):
            return []

    with pytest.raises(ValueError, match="count"):
        update_index(
            collection, [Chunk("other.md", 0, "other")], Broken(), embedder_id="v1"
        )
    assert collection.count() == 1

    class WrongDimension:
        dimensions = 3

        def embed(self, texts):
            return [[1.0, 0.1] for _ in texts]

    with pytest.raises(ValueError, match="inconsistent"):
        update_index(
            collection,
            [Chunk("other.md", 0, "other")],
            WrongDimension(),
            embedder_id="v2",
        )
    assert collection.count() == 1
    assert (
        update_index(collection, [], embedder, embedder_id="v1", allow_empty=True)[
            "deleted"
        ]
        == 1
    )
    assert search_index(collection, embedder, "query", embedder_id="v1") == []
