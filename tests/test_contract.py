"""Tests for the structured result contract."""

import pytest
from pydantic import ValidationError

from ai.contract import ContractError, CrewResult, fallback_result, parse_crew_result

VALID = """
Итог проверки:
{"verdict": "needs_rework", "score": 55, "summary": "Нет критериев приёмки",
 "findings": [{"code": "missing_acceptance_criteria", "severity": "blocker",
 "message": "Критерии не заданы"}],
 "recommendations": ["Добавьте критерии"], "changed_files": [],
 "sources": ["assess_work_item"]}
"""


def test_parse_crew_result_extracts_json_from_prose() -> None:
    result = parse_crew_result(VALID)

    assert result.verdict == "needs_rework"
    assert result.score == 55
    assert result.findings[0].severity == "blocker"


def test_parse_crew_result_rejects_prose_without_json() -> None:
    with pytest.raises(ContractError):
        parse_crew_result("Задача выглядит нормально")


def test_parse_crew_result_rejects_invalid_verdict() -> None:
    with pytest.raises(ContractError):
        parse_crew_result('{"verdict": "maybe", "score": 10, "summary": "x"}')


def test_crew_result_rejects_score_out_of_range() -> None:
    with pytest.raises(ValidationError):
        CrewResult(verdict="ready", score=101, summary="x")


def test_fallback_result_is_blocked_and_mentions_reason() -> None:
    result = fallback_result("мусор", "нет JSON")

    assert result.verdict == "blocked"
    assert result.score == 0
    assert result.findings[0].code == "contract_violation"
