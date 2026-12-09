"""Validated contract for everything the Crew hands back to people."""

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

Verdict = Literal["ready", "needs_rework", "blocked"]


class Finding(BaseModel):
    """One actionable defect found in a task or in the backend code."""

    code: str = Field(min_length=1, max_length=120)
    severity: Literal["blocker", "warning", "info"]
    message: str = Field(min_length=1, max_length=2000)


class CrewResult(BaseModel):
    """Structured output of the two-agent Crew, validated before publication."""

    verdict: Verdict
    score: int = Field(ge=0, le=100)
    summary: str = Field(min_length=1, max_length=4000)
    findings: list[Finding] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)

    @field_validator("recommendations")
    @classmethod
    def _strip_empty(cls, values: list[str]) -> list[str]:
        return [value.strip() for value in values if value.strip()]


class ContractError(ValueError):
    """Raised when the model output does not satisfy the result contract."""


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_crew_result(raw: str) -> CrewResult:
    """Parse and validate the model output, tolerating surrounding prose."""

    candidate = raw.strip()
    if not candidate.startswith("{"):
        match = _JSON_BLOCK.search(candidate)
        if match is None:
            raise ContractError("в ответе нет JSON-объекта результата")
        candidate = match.group(0)

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as error:
        raise ContractError(f"ответ не является JSON: {error.msg}") from error

    try:
        return CrewResult.model_validate(payload)
    except ValidationError as error:
        raise ContractError(
            f"ответ нарушает контракт: {error.error_count()} ошибок"
        ) from error


def fallback_result(raw: str, error: str) -> CrewResult:
    """Wrap an invalid model answer in a conservative contract instance."""

    return CrewResult(
        verdict="blocked",
        score=0,
        summary="Ответ модели не прошёл валидацию контракта.",
        findings=[
            Finding(
                code="contract_violation",
                severity="blocker",
                message=error,
            )
        ],
        recommendations=[
            "Повторить запуск Crew или исправить промпт, чтобы модель вернула JSON.",
        ],
        sources=[raw[:500]] if raw else [],
    )
