"""CrewAI tool wrappers around the pure, testable tool functions."""

from crewai.tools import tool

from ai.config import AISettings
from ai.tools.assess_work_item import assess_work_item as _assess_work_item
from ai.tools.code_tools import read_file as _read_file
from ai.tools.code_tools import run_linter as _run_linter
from ai.tools.code_tools import search_codebase as _search_codebase
from ai.tools.rag_pipeline import search_docs as _search_docs

ASSESS_DESCRIPTION = (
    "Проверяет готовность задачи WorkTrack. Передай один JSON-объект строкой с "
    "полями title, description, acceptance_criteria, priority, assignee, due_date, "
    "dependencies. Возвращает JSON со score, ready, findings и recommendations."
)
READ_FILE_DESCRIPTION = (
    "Читает текстовый файл бэкенда WorkTrack по пути относительно AI_REPO_ROOT. "
    "Возвращает JSON с содержимым и числом строк. Секреты и .env запрещены."
)
SEARCH_DESCRIPTION = (
    "Ищет подстроку в коде и документации бэкенда WorkTrack. Возвращает JSON со "
    "списком совпадений: путь, номер строки и текст. Используй до чтения файла."
)
LINTER_DESCRIPTION = (
    "Запускает ruff в репозитории бэкенда. Возвращает JSON с кодом возврата и "
    "диагностикой. Если вывод пуст и returncode 0 — замечаний нет; не выдумывай их."
)
RAG_DESCRIPTION = (
    "Семантический поиск по документации и коду бэкенда (README, ADR, CONTRIBUTING, "
    "docstrings). Возвращает JSON с фрагментами и источниками. Опирайся на найденное "
    "и указывай источники; если ничего не найдено, скажи об этом."
)


@tool("assess_work_item", description=ASSESS_DESCRIPTION)
def assess_work_item(work_item_json: str) -> str:
    return _assess_work_item(work_item_json)


@tool("read_file", description=READ_FILE_DESCRIPTION)
def read_file(relative_path: str) -> str:
    return _read_file(relative_path)


@tool("search_codebase", description=SEARCH_DESCRIPTION)
def search_codebase(query: str) -> str:
    return _search_codebase(query)


@tool("run_linter", description=LINTER_DESCRIPTION)
def run_linter(paths: str = ".") -> str:
    return _run_linter(paths=paths)


@tool("search_docs", description=RAG_DESCRIPTION)
def search_docs(query: str) -> str:
    return _search_docs(query)


def build_tools(settings: AISettings | None = None) -> list[object]:
    """Return the tool set for one Crew run.

    Settings are read when a tool is called, so an alternative ``AI_REPO_ROOT``
    requires no code change.
    """

    del settings
    return [
        assess_work_item,
        read_file,
        search_codebase,
        run_linter,
        search_docs,
    ]
