"""End-to-end contract tests for the two-agent Crew (fake LLM, no network)."""

from pathlib import Path

import pytest

import ai.run_crew as run_crew_module
from ai.config import AISettings
from ai.run_crew import CrewTimeoutError, build_crew, run_crew
from ai.tools.crew_tools import build_tools

VALID_JSON = (
    '{"verdict": "ready", "score": 90, "summary": "Постановка полная",'
    ' "findings": [], "recommendations": [], "changed_files": [],'
    ' "sources": ["assess_work_item"]}'
)


class FakeCrew:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    def kickoff(self) -> str:
        self.calls += 1
        return self.answer


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AISettings:
    monkeypatch.chdir(tmp_path)
    return AISettings(_env_file=None, crew_timeout_seconds=30)


def test_schema_tool_is_attached_to_the_actual_crew(settings: AISettings) -> None:
    from ai.gigachat_llm import GigaChatCrewLLM

    llm = GigaChatCrewLLM(
        credentials="not-used-by-fake",
        model="GigaChat-2-Pro",
        scope="GIGACHAT_API_PERS",
        verify_ssl_certs=True,
        client=object(),
    )
    tools = build_tools(settings)
    crew = build_crew("Проверь API", settings, llm=llm, tools=tools)

    schema_tool = next(
        tool for tool in crew.agents[0].tools if tool.name == "get_openapi_schema"
    )
    assert schema_tool.args_schema.model_fields == {}
    assert schema_tool not in crew.agents[1].tools


def test_run_crew_returns_valid_contract(
    settings: AISettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeCrew(VALID_JSON)
    monkeypatch.setattr(run_crew_module, "build_crew", lambda *a, **k: fake)

    result = run_crew("проверь задачу", settings)

    assert fake.calls == 1
    assert result.contract_error is None
    assert result.result.verdict == "ready"
    assert result.trace_path.exists()


def test_run_crew_wraps_contract_violation(
    settings: AISettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_crew_module, "build_crew", lambda *a, **k: FakeCrew("просто текст")
    )

    result = run_crew("проверь задачу", settings)

    assert result.contract_error is not None
    assert result.result.verdict == "blocked"
    assert result.result.findings[0].code == "contract_violation"


def test_run_crew_times_out_with_readable_error(
    settings: AISettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SlowCrew:
        def kickoff(self) -> str:
            import time

            time.sleep(3)
            return VALID_JSON

    fast_settings = settings.model_copy(update={"crew_timeout_seconds": 1})
    monkeypatch.setattr(run_crew_module, "build_crew", lambda *a, **k: SlowCrew())

    with pytest.raises(CrewTimeoutError, match="не завершился"):
        run_crew("проверь задачу", fast_settings)
