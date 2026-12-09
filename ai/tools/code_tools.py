"""Read-only tools that let the assistant inspect the WorkTrack backend.

Every public function returns a JSON string and never raises for expected
failures: the agent receives a machine-readable error and can try another
action instead of crashing the Crew.
"""

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from ai.config import AISettings

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".cfg",
    ".ini",
    ".txt",
    ".example",
    ".sh",
    "Dockerfile",
    "Makefile",
}
DENY_PATTERNS = (
    re.compile(r"(^|/)\.env"),
    re.compile(r"(^|/)id_(rsa|ed25519)"),
    re.compile(r"\.(pem|key|p12|pfx)$"),
    re.compile(r"(^|/)secrets?/"),
    re.compile(
        r"(^|/)(\.git|\.venv|venv|__pycache__|\.pytest_cache|\.ruff_cache|node_modules)(/|$)"
    ),
)


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _error(code: str, message: str) -> str:
    return _json({"status": "error", "code": code, "message": message})


def is_denied(relative_path: str) -> bool:
    """Return True when a path must never be read by the assistant."""

    return any(pattern.search(relative_path) for pattern in DENY_PATTERNS)


def resolve_repo_path(relative_path: str, settings: AISettings | None = None) -> Path:
    """Resolve a path inside ``AI_REPO_ROOT`` and reject escapes."""

    settings = settings or AISettings()
    root = settings.ai_repo_root.expanduser().resolve()
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("путь выходит за пределы AI_REPO_ROOT")
    return candidate


def iter_repo_files(root: Path):
    """Walk only permitted directories and never follow filesystem links."""

    for directory, names, files in os.walk(root, followlinks=False):
        base = Path(directory)
        names[:] = [
            name
            for name in sorted(names)
            if not (base / name).is_symlink()
            and not is_denied((base / name).relative_to(root).as_posix())
        ]
        for name in sorted(files):
            path = base / name
            if not path.is_symlink() and not is_denied(
                path.relative_to(root).as_posix()
            ):
                yield path


def read_file(relative_path: str, settings: AISettings | None = None) -> str:
    """Read one text file from the backend repository."""

    settings = settings or AISettings()
    normalized = relative_path.strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized:
        return _error("empty_path", "Укажите путь к файлу относительно AI_REPO_ROOT.")
    if is_denied(normalized):
        return _error("denied_path", f"Файл {normalized} запрещён политикой deny-list.")
    try:
        path = resolve_repo_path(normalized, settings)
    except ValueError as error:
        return _error("outside_repo", str(error))

    root = settings.ai_repo_root.expanduser().resolve()
    if is_denied(path.relative_to(root).as_posix()):
        return _error("denied_path", "Целевой файл запрещён политикой deny-list.")
    if not path.is_file():
        return _error("not_found", f"Файл {normalized} не найден.")
    if path.stat().st_size > settings.tool_max_file_bytes:
        return _error(
            "file_too_large",
            f"Файл {normalized} больше {settings.tool_max_file_bytes} байт.",
        )
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return _error("binary_file", f"Файл {normalized} не является текстовым.")
    return _json(
        {
            "status": "ok",
            "path": normalized,
            "lines": len(content.splitlines()),
            "content": content,
        }
    )


def search_codebase(query: str, settings: AISettings | None = None) -> str:
    """Search the backend repository for a literal substring."""

    settings = settings or AISettings()
    needle = query.strip()
    if not needle:
        return _error("empty_query", "Укажите строку поиска.")
    try:
        root = settings.ai_repo_root.expanduser().resolve()
    except OSError as error:
        return _error("repo_unavailable", str(error))
    if not root.is_dir():
        return _error("repo_unavailable", f"AI_REPO_ROOT {root} недоступен.")

    matches: list[dict[str, Any]] = []
    for path in iter_repo_files(root):
        if len(matches) >= settings.tool_max_results:
            break
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if is_denied(relative) or path.suffix not in TEXT_SUFFIXES:
            continue
        if path.stat().st_size > settings.tool_max_file_bytes:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(lines, start=1):
            if needle.lower() in line.lower():
                matches.append(
                    {"path": relative, "line": number, "text": line.strip()[:200]}
                )
                if len(matches) >= settings.tool_max_results:
                    break

    return _json({"status": "ok", "query": needle, "matches": matches})


def run_linter(settings: AISettings | None = None, paths: str = ".") -> str:
    """Run ruff on the backend repository and return its diagnostics."""

    settings = settings or AISettings()
    root = settings.ai_repo_root.expanduser().resolve()
    if not root.is_dir():
        return _error("repo_unavailable", f"AI_REPO_ROOT {root} недоступен.")
    try:
        target = resolve_repo_path(paths, settings)
    except ValueError as error:
        return _error("outside_repo", str(error))
    if is_denied(target.relative_to(root).as_posix()):
        return _error("denied_path", "Путь запрещён политикой deny-list.")
    if not target.exists():
        return _error("not_found", "Указанный путь не существует.")
    command = [
        "ruff",
        "check",
        "--output-format",
        "concise",
        "--no-fix",
        "--no-cache",
        "--",
        str(target),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=settings.linter_timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return _error("linter_missing", "ruff не установлен в окружении помощника.")
    except subprocess.TimeoutExpired:
        return _error(
            "linter_timeout",
            f"ruff не завершился за {settings.linter_timeout_seconds} с.",
        )

    if completed.returncode not in (0, 1):
        return _json(
            {
                "status": "error",
                "code": "linter_failed",
                "message": "Ruff завершился аварийно; результат проверки неизвестен.",
                "returncode": completed.returncode,
                "stderr": completed.stderr[-4000:],
            }
        )
    return _json(
        {
            "status": "ok",
            "returncode": completed.returncode,
            "command": " ".join(command),
            "stdout": completed.stdout[-8000:],
            "stderr": completed.stderr[-4000:],
        }
    )
