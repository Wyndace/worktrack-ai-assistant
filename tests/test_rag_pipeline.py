"""Tests for the RAG pipeline with an offline embedder (no Ollama, no network)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("chromadb")

from ai.config import AISettings
from ai.tools.rag_pipeline import (
    DeterministicEmbedder,
    build_index,
    chunk_text,
    collect_chunks,
    contains_secret,
    search_docs,
)


@pytest.fixture
def repo(tmp_path: Path) -> AISettings:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "adr-001.md").write_text(
        "# ADR 001\n\nПриложение использует Litestar и Piccolo ORM, "
        "миграции применяются через piccolo migrations.\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# WorkTrack\n\nЗапуск через docker compose up --build.\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text("GIGACHAT_CREDENTIALS=secret-value\n")
    (tmp_path / "deploy.key").write_text("-----BEGIN PRIVATE KEY-----\n")
    return AISettings(
        _env_file=None,
        ai_repo_root=tmp_path,
        ai_assistant_root=tmp_path / "absent-assistant",
        rag_top_k=3,
    )


def test_chunk_text_splits_with_overlap() -> None:
    chunks = chunk_text("a" * 10, size=4, overlap=2)

    assert chunks == ["aaaa", "aaaa", "aaaa", "aaaa"]
    assert all(len(chunk) == 4 for chunk in chunks)


def test_chunk_text_skips_blank_documents() -> None:
    assert chunk_text("   \n\n  ", size=100, overlap=0) == []


def test_contains_secret_detects_tokens_and_keys() -> None:
    assert contains_secret("token = supersecretvalue")
    assert contains_secret("-----BEGIN RSA PRIVATE KEY-----")
    assert not contains_secret("обычный текст документации")


def test_collect_chunks_includes_assistant_docs_with_separate_sources(
    tmp_path: Path,
) -> None:
    backend = tmp_path / "backend"
    assistant = tmp_path / "assistant"
    backend.mkdir()
    (backend / "README.md").write_text("Backend documentation", encoding="utf-8")
    (assistant / "docs").mkdir(parents=True)
    (assistant / "README.md").write_text("Assistant documentation", encoding="utf-8")
    (assistant / "docs" / "adr.md").write_text("Assistant decision", encoding="utf-8")
    (assistant / "docs" / ".env.md").write_text("excluded", encoding="utf-8")
    s = AISettings(_env_file=None, ai_repo_root=backend, ai_assistant_root=assistant)

    sources = {chunk["source"] for chunk in collect_chunks(s)}
    assert sources == {"README.md", "assistant/README.md", "assistant/docs/adr.md"}


def test_collect_chunks_skips_environment_and_symlinks(repo: AISettings) -> None:
    root = repo.ai_repo_root
    (root / ".venv").mkdir()
    (root / ".venv" / "hidden.py").write_text("private-test-marker", encoding="utf-8")
    (root / "docs" / "linked.md").symlink_to(root / ".env")
    chunks = collect_chunks(repo)
    assert all("private-test-marker" not in chunk["text"] for chunk in chunks)
    assert all(chunk["source"] != "docs/linked.md" for chunk in chunks)


def test_collect_chunks_skips_deny_list_and_secrets(repo: AISettings) -> None:
    chunks = collect_chunks(repo)

    sources = {chunk["source"] for chunk in chunks}
    assert sources == {"README.md", "docs/adr-001.md"}


def test_build_index_and_search_return_sources(repo: AISettings) -> None:
    collection = build_index(repo, embedder=DeterministicEmbedder(), client=None)

    payload = json.loads(
        search_docs(
            "piccolo migrations",
            repo,
            embedder=DeterministicEmbedder(),
            collection=collection,
        )
    )

    assert payload["status"] == "ok"
    assert payload["hits"]
    assert any("adr-001" in hit["source"] for hit in payload["hits"])


def test_rebuild_removes_deleted_and_newly_denied_documents(
    repo: AISettings,
) -> None:
    import chromadb

    client = chromadb.EphemeralClient()
    embedder = DeterministicEmbedder()
    collection = build_index(repo, embedder=embedder, client=client)
    assert collection.count() >= 2
    (repo.ai_repo_root / "README.md").unlink()
    (repo.ai_repo_root / "docs" / "adr-001.md").write_text(
        "-----BEGIN PRIVATE KEY-----", encoding="utf-8"
    )

    rebuilt = build_index(repo, embedder=embedder, client=client)
    assert rebuilt.count() == 0


def test_failed_embedding_does_not_remove_existing_rows(repo: AISettings) -> None:
    import chromadb

    client = chromadb.EphemeralClient()
    collection = build_index(repo, embedder=DeterministicEmbedder(), client=client)
    before = set(collection.get(include=[])["ids"])
    (repo.ai_repo_root / "README.md").unlink()

    class BrokenEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic failure"):
        build_index(repo, embedder=BrokenEmbedder(), client=client)
    assert set(collection.get(include=[])["ids"]) == before


def test_failed_upsert_never_calls_delete(repo: AISettings) -> None:
    class FailingCollection:
        def upsert(self, **kwargs: object) -> None:
            raise RuntimeError("synthetic upsert failure")

        def get(self, **kwargs: object) -> dict[str, list]:
            return {"ids": [], "metadatas": []}

        def delete(self, **kwargs: object) -> None:
            raise AssertionError("must not delete after failed upsert")

    class FakeClient:
        def get_or_create_collection(self, **kwargs: object) -> FailingCollection:
            return FailingCollection()

    with pytest.raises(RuntimeError, match="synthetic upsert failure"):
        build_index(repo, embedder=DeterministicEmbedder(), client=FakeClient())


def test_search_reports_unavailable_embedding_without_traceback(
    repo: AISettings,
) -> None:
    class BrokenEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("sensitive details")

    class Collection:
        def query(self, **kwargs: object) -> object:
            raise AssertionError("query must not run after embedding fails")

    raw = search_docs(
        "question", repo, embedder=BrokenEmbedder(), collection=Collection()
    )
    assert json.loads(raw)["code"] == "search_unavailable"
    assert "sensitive details" not in raw


def test_rebuild_embeds_only_changed_chunks(repo: AISettings) -> None:
    import chromadb

    class CountingEmbedder(DeterministicEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.batch_sizes: list[int] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.batch_sizes.append(len(texts))
            return super().embed(texts)

    client = chromadb.EphemeralClient()
    embedder = CountingEmbedder()
    build_index(repo, embedder=embedder, client=client)
    first = embedder.batch_sizes[-1]
    build_index(repo, embedder=embedder, client=client)
    assert embedder.batch_sizes == [first]
    (repo.ai_repo_root / "README.md").write_text("# Changed", encoding="utf-8")
    build_index(repo, embedder=embedder, client=client)
    assert embedder.batch_sizes[-1] == 1


def test_build_index_uses_ephemeral_client_without_persisting(
    repo: AISettings, tmp_path: Path
) -> None:
    import chromadb

    client = chromadb.EphemeralClient()
    collection = build_index(repo, embedder=DeterministicEmbedder(), client=client)

    assert collection.count() >= 2
    assert not (tmp_path / "ai/rag-index").exists()
