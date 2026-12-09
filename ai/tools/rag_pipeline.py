"""Retrieval-Augmented Generation over the backend documentation and code.

The pipeline keeps short-term memory (the current Crew run) apart from the
long-term vector store: only files that pass the deny-list and the secret scan
are chunked and embedded.
"""

import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol

from ai.config import AISettings
from ai.tools.code_tools import TEXT_SUFFIXES, is_denied, iter_repo_files

SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(password|secret|token)\s*=\s*\S{8,}"),
)


class Embedder(Protocol):
    """Minimal embedding contract used by the vector store."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text."""


class OllamaEmbedder:
    """Embed texts with a local Ollama model, retrying transient failures."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        *,
        timeout: int = 30,
        attempts: int = 2,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.attempts = max(2, attempts)

    def embed(self, texts: list[str]) -> list[list[float]]:
        last_error: Exception | None = None
        for _ in range(self.attempts):
            try:
                return [self._embed_one(text) for text in texts]
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                last_error = error
        raise RuntimeError(f"Ollama embeddings недоступны: {last_error}")

    def _embed_one(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        embedding = body.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Ollama вернул пустой вектор")
        return [float(value) for value in embedding]


class DeterministicEmbedder:
    """Offline embedder for tests and CI: stable hashed bag of words."""

    def __init__(self, dimensions: int = 32) -> None:
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for word in re.findall(r"\w+", text.lower()):
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                vector[digest[0] % self.dimensions] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors


def chunk_text(text: str, *, size: int, overlap: int) -> list[str]:
    """Split text into overlapping character chunks on paragraph boundaries."""

    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(cleaned):
        chunks.append(cleaned[start : start + size])
        if start + size >= len(cleaned):
            break
        start += step
    return chunks


def contains_secret(text: str) -> bool:
    """Return True when the fragment looks like a leaked credential."""

    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def collect_chunks(
    settings: AISettings | None = None,
    *,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Walk the backend repository and return indexable, sanitized chunks."""

    settings = settings or AISettings()
    base = (root or settings.ai_repo_root).expanduser().resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"AI_REPO_ROOT {base} недоступен")

    assistant_root = settings.ai_assistant_root.expanduser().resolve()
    sources = [
        (path, path.relative_to(base).as_posix()) for path in iter_repo_files(base)
    ]
    assistant_readme = assistant_root / "README.md"
    if assistant_readme.is_file() and not assistant_readme.is_symlink():
        sources.append((assistant_readme, "assistant/README.md"))
    assistant_docs = assistant_root / "docs"
    if assistant_docs.is_dir() and not assistant_docs.is_symlink():
        sources.extend(
            (path, f"assistant/docs/{path.relative_to(assistant_docs).as_posix()}")
            for path in iter_repo_files(assistant_docs)
            if path.suffix == ".md"
        )

    chunks: list[dict[str, Any]] = []
    for path, relative in sources:
        if not path.is_file():
            continue
        if is_denied(relative) or path.suffix not in TEXT_SUFFIXES:
            continue
        if path.stat().st_size > settings.tool_max_file_bytes:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if contains_secret(text):
            continue
        for number, chunk in enumerate(
            chunk_text(
                text,
                size=settings.rag_chunk_chars,
                overlap=settings.rag_chunk_overlap,
            )
        ):
            chunks.append(
                {
                    "id": f"{relative}#{number}",
                    "text": chunk,
                    "source": relative,
                    "chunk": number,
                }
            )
    return chunks


def build_index(
    settings: AISettings | None = None,
    *,
    embedder: Embedder | None = None,
    client: Any | None = None,
    root: Path | None = None,
) -> Any:
    """Create (or rebuild) the ChromaDB collection from repository documents."""

    import chromadb

    settings = settings or AISettings()
    embedder = embedder or OllamaEmbedder(
        settings.ollama_embedding_model, settings.ollama_base_url
    )
    client = client or chromadb.PersistentClient(path=str(settings.rag_index_path))
    collection = client.get_or_create_collection(
        name="worktrack_docs", metadata={"hnsw:space": "cosine"}
    )

    chunks = collect_chunks(settings, root=root)
    ids = [chunk["id"] for chunk in chunks]
    stored = collection.get(include=["metadatas"])
    previous = dict(zip(stored["ids"], stored["metadatas"], strict=True))
    embedder_id = (
        f"{type(embedder).__module__}.{type(embedder).__qualname__}:"
        f"{getattr(embedder, 'model', '')}:{getattr(embedder, 'dimensions', '')}"
    )
    for chunk in chunks:
        chunk["content_sha256"] = hashlib.sha256(
            chunk["text"].encode("utf-8")
        ).hexdigest()
    changed = [
        chunk
        for chunk in chunks
        if (previous.get(chunk["id"]) or {}).get("content_sha256")
        != chunk["content_sha256"]
        or (previous.get(chunk["id"]) or {}).get("embedder_id") != embedder_id
    ]
    if changed:
        collection.upsert(
            ids=[chunk["id"] for chunk in changed],
            documents=[chunk["text"] for chunk in changed],
            embeddings=embedder.embed([chunk["text"] for chunk in changed]),
            metadatas=[
                {
                    "source": chunk["source"],
                    "chunk": chunk["chunk"],
                    "content_sha256": chunk["content_sha256"],
                    "embedder_id": embedder_id,
                }
                for chunk in changed
            ],
        )
    stale_ids = sorted(set(stored["ids"]) - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)
    return collection


def search_docs(
    query: str,
    settings: AISettings | None = None,
    *,
    embedder: Embedder | None = None,
    collection: Any | None = None,
) -> str:
    """Return the most relevant documentation fragments with their sources."""

    settings = settings or AISettings()
    if not query.strip():
        return json.dumps(
            {"status": "error", "code": "empty_query"}, ensure_ascii=False
        )
    if collection is None:
        try:
            collection = build_index(settings, embedder=embedder)
        except Exception as error:
            return json.dumps(
                {
                    "status": "error",
                    "code": "index_unavailable",
                    "message": f"Индекс недоступен: {error}",
                },
                ensure_ascii=False,
            )

    embedder = embedder or OllamaEmbedder(
        settings.ollama_embedding_model, settings.ollama_base_url
    )
    try:
        result = collection.query(
            query_embeddings=embedder.embed([query]),
            n_results=settings.rag_top_k,
        )
    except Exception:
        # Do not expose provider exception details, which may contain local data.
        return json.dumps(
            {
                "status": "error",
                "code": "search_unavailable",
                "message": "Поиск недоступен.",
            },
            ensure_ascii=False,
        )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    hits = [
        {
            "source": metadata.get("source"),
            "chunk": metadata.get("chunk"),
            "distance": distance,
            "text": document,
        }
        for document, metadata, distance in zip(
            documents, metadatas, distances, strict=False
        )
    ]
    return json.dumps(
        {"status": "ok", "query": query, "hits": hits}, ensure_ascii=False
    )
