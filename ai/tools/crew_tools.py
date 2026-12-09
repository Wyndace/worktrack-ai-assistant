"""CrewAI tool wrappers around the pure, testable tool functions."""

from crewai.tools import tool

from ai.config import AISettings
from ai.tools.assess_work_item import assess_work_item as _assess_work_item
from ai.tools.code_tools import read_file as _read_file
from ai.tools.code_tools import run_linter as _run_linter
from ai.tools.code_tools import search_codebase as _search_codebase
from ai.tools.openapi_client import crewai_tools as openapi_tools
from ai.tools.rag_pipeline import search_docs as _search_docs


@tool("assess_work_item")
def assess_work_item(work_item_json: str) -> str:
    """Проверяет готовность задачи WorkTrack. Передай один JSON-объект строкой с
    полями title, description, acceptance_criteria, priority, assignee, due_date,
    dependencies. Возвращает JSON со score, ready, findings и recommendations.
    """
    return _assess_work_item(work_item_json)


@tool("read_file")
def read_file(relative_path: str) -> str:
    """Читает текстовый файл бэкенда WorkTrack по пути относительно AI_REPO_ROOT.
    Возвращает JSON с содержимым и числом строк. Секреты и .env запрещены.
    """
    return _read_file(relative_path)


@tool("search_codebase")
def search_codebase(query: str) -> str:
    """Ищет подстроку в коде и документации бэкенда WorkTrack. Возвращает JSON со
    списком совпадений: путь, номер строки и текст. Используй до чтения файла.
    """
    return _search_codebase(query)


@tool("run_linter")
def run_linter(paths: str = ".") -> str:
    """Запускает ruff в репозитории бэкенда. Возвращает JSON с кодом возврата и
    диагностикой. Если вывод пуст и returncode 0 — замечаний нет, не выдумывай их.
    """
    return _run_linter(paths=paths)


@tool("search_docs")
def search_docs(query: str) -> str:
    """Семантический поиск по документации и коду бэкенда (README, ADR,
    CONTRIBUTING, docstrings). Возвращает JSON с фрагментами и источниками.
    Опирайся на найденное и указывай источники.
    """
    return _search_docs(query)


def build_tools(settings: AISettings | None = None) -> list[object]:
    """Return the tool set for one Crew run.

    Settings are read when a tool is called, so an alternative ``AI_REPO_ROOT``
    requires no code change.
    """

    return [
        assess_work_item,
        read_file,
        search_codebase,
        run_linter,
        search_docs,
        *openapi_tools(settings),
    ]
