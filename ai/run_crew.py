"""Two-agent Crew: analysis of a WorkTrack request and independent review."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from crewai import Agent, Crew, Process, Task

from ai.config import AISettings
from ai.contract import ContractError, CrewResult, fallback_result, parse_crew_result
from ai.llm_factory import get_llm
from ai.tools.crew_tools import build_tools

DEFAULT_REQUEST = """
Проверь постановку задачи WorkTrack и оцени, готова ли она к передаче исполнителю.

Название: Добавить комментарии к рабочему треку.
Описание: Пользователь добавляет текстовый комментарий к существующему треку и
видит его в хронологической истории.
Критерии приёмки:
1. POST /tracks/{id}/comments возвращает 201 для валидного текста.
2. GET /tracks/{id}/comments сортирует комментарии по created_at.
3. Пустой комментарий возвращает 400 с кодом validation_error.
Приоритет: high. Исполнитель: backend. Срок: 2026-10-15. Зависимости: WT-01.
""".strip()

ANALYST_ROLE = "Аналитик качества постановок WorkTrack"
ANALYST_GOAL = (
    "До передачи задачи исполнителю выявить неполноту, неоднозначность и "
    "непроверяемые критерии, подтверждая вывод инструментами"
)
ANALYST_BACKSTORY = (
    "Ты работаешь в команде WorkTrack. Для оценки постановки обязательно вызывай "
    "assess_work_item; для проверки контекста используй search_docs, read_file, "
    "search_codebase и run_linter. Основывай вывод только на их JSON-результатах."
)

REVIEWER_ROLE = "Ревьюер результата AI-помощника"
REVIEWER_GOAL = (
    "Проверить, что каждое замечание аналитика подтверждено доказательством, и "
    "вернуть валидный JSON-контракт результата"
)
REVIEWER_BACKSTORY = (
    "Ты независимо проверяешь результат аналитика: сверяешь замечания с выводами "
    "инструментов, убираешь неподтверждённые утверждения и формируешь итоговый "
    "JSON строго по контракту. Ты не выдумываешь дефекты, которых нет в отчётах."
)

CONTRACT_INSTRUCTION = """
Верни ТОЛЬКО JSON-объект без markdown-разметки и пояснений:
{
  "verdict": "ready" | "needs_rework" | "blocked",
  "score": 0-100,
  "summary": "краткий итог для человека",
  "findings": [{"code": "...", "severity": "blocker|warning|info", "message": "..."}],
  "recommendations": ["..."],
  "changed_files": ["..."],
  "sources": ["путь или идентификатор доказательства"]
}
""".strip()


class CrewTimeoutError(RuntimeError):
    """Raised when the Crew exceeds the configured execution budget."""


@dataclass(frozen=True)
class CrewRun:
    """Result of one Crew execution together with its structured contract."""

    result: CrewResult
    raw: str
    trace_path: Path
    contract_error: str | None = None


def _trace_path(provider: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("ai/traces") / f"crew-{provider}-{stamp}.jsonl"


def _write_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")


def build_crew(
    request: str,
    settings: AISettings | None = None,
    *,
    llm: Any | None = None,
    tools: list[Any] | None = None,
) -> Crew:
    """Build the two-agent sequential Crew for one request."""

    settings = settings or AISettings()
    llm = llm or get_llm(settings)
    tools = tools if tools is not None else build_tools(settings)

    analyst = Agent(
        role=ANALYST_ROLE,
        goal=ANALYST_GOAL,
        backstory=ANALYST_BACKSTORY,
        llm=llm,
        tools=tools,
        allow_delegation=False,
        max_iter=settings.agent_max_iter,
        verbose=True,
    )
    reviewer = Agent(
        role=REVIEWER_ROLE,
        goal=REVIEWER_GOAL,
        backstory=REVIEWER_BACKSTORY,
        llm=llm,
        tools=[tool for tool in tools if getattr(tool, "name", "") == "read_file"],
        allow_delegation=False,
        max_iter=settings.agent_max_iter,
        verbose=True,
    )

    analysis = Task(
        description=(
            f"Проверь постановку WorkTrack.\n\n{request}\n\n"
            "Обязательно вызови assess_work_item и, если задача ссылается на код "
            "или документацию, используй search_docs/search_codebase/read_file. "
            "Для вопросов об API сначала вызови get_openapi_schema; если схема "
            "недоступна, сообщи об этом и не выдумывай методы или пути. "
            f"\n\n{CONTRACT_INSTRUCTION}"
        ),
        expected_output="JSON-объект результата проверки постановки.",
        agent=analyst,
    )
    review = Task(
        description=(
            "Проверь черновик аналитика: каждое замечание должно опираться на "
            "вывод инструмента. Убери неподтверждённые пункты, при необходимости "
            "перечитай файл через read_file. Верни финальный JSON по контракту."
            f"\n\n{CONTRACT_INSTRUCTION}"
        ),
        expected_output="Финальный JSON-объект результата по контракту CrewResult.",
        agent=reviewer,
        context=[analysis],
    )

    return Crew(
        agents=[analyst, reviewer],
        tasks=[analysis, review],
        process=Process.sequential,
        verbose=True,
    )


def run_crew(
    request: str,
    settings: AISettings | None = None,
    *,
    llm: Any | None = None,
    tools: list[Any] | None = None,
) -> CrewRun:
    """Run the Crew with a hard timeout and validate the structured result."""

    settings = settings or AISettings()
    crew = build_crew(request, settings, llm=llm, tools=tools)
    trace_path = _trace_path(settings.llm_provider)
    _write_event(
        trace_path,
        {
            "event": "run_started",
            "provider": settings.llm_provider,
            "model": settings.active_model,
            "request": request,
        },
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(crew.kickoff)
        try:
            raw = str(future.result(timeout=settings.crew_timeout_seconds))
        except FutureTimeout as error:
            raise CrewTimeoutError(
                f"Crew не завершился за {settings.crew_timeout_seconds} с. "
                "Уменьшите задачу или увеличьте AI_CREW_TIMEOUT_SECONDS."
            ) from error

    contract_error: str | None = None
    try:
        result = parse_crew_result(raw)
    except ContractError as error:
        contract_error = str(error)
        result = fallback_result(raw, contract_error)

    _write_event(
        trace_path,
        {
            "event": "run_completed",
            "contract_error": contract_error,
            "result": result.model_dump(),
        },
    )
    return CrewRun(
        result=result,
        raw=raw,
        trace_path=trace_path,
        contract_error=contract_error,
    )


def env_request() -> str:
    """Return the request from ``AI_REQUEST`` or the built-in demo request."""

    return os.environ.get("AI_REQUEST", DEFAULT_REQUEST)
