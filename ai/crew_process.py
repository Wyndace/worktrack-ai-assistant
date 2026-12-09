"""Bounded process execution for a Crew run.

A thread timeout cannot stop a running model call. A fresh spawned process gives
this boundary an owned worker which can be terminated and reaped. The model and
Crew are constructed in the child rather than pickling provider clients.
"""

import json
import multiprocessing
import os
import tempfile
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path

from ai.config import AISettings


class CrewTimeoutError(RuntimeError):
    """The owned Crew worker did not finish within the configured interval."""


class CrewWorkerError(RuntimeError):
    """The owned Crew worker exited without a usable result."""


def _crew_worker(
    connection: Connection, request: str, settings: AISettings, trace_dir: str
) -> None:
    """Build and execute the Crew in its own process."""
    try:
        from ai.run_crew import build_crew

        trace = Path(trace_dir) / "tool.jsonl"
        os.environ["WORKTRACK_TRACE_FILE"] = str(trace)
        raw = str(build_crew(request, settings).kickoff())
        assessment = _successful_assessment(trace)
        if assessment is None:
            connection.send(("tool_missing", ""))
            return
        if not _assessment_agrees_with_result(assessment, raw):
            connection.send(("tool_conflict", ""))
            return
        connection.send(("ok", raw))
    except Exception:
        # Avoid serializing provider exceptions, which might contain credentials.
        connection.send(
            ("error", "Ошибка выполнения Crew; проверьте настройки модели.")
        )
    finally:
        connection.close()


def _successful_assessment(path: Path) -> dict | None:
    """Read the most recent observed successful assessment, not a self-report."""

    if not path.is_file():
        return None
    result = None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if (
                isinstance(event, dict)
                and event.get("event") == "tool_called"
                and event.get("tool") == "assess_work_item"
                and isinstance(event.get("output"), dict)
                and event["output"].get("status") == "ok"
            ):
                result = event["output"]
    except (OSError, ValueError, TypeError):
        return None
    return result


def _assessment_agrees_with_result(assessment: dict, raw: str) -> bool:
    """Reject claims of readiness or score that contradict the observed Tool."""

    from ai.contract import ContractError, parse_crew_result

    try:
        result = parse_crew_result(raw)
    except ContractError:
        return True  # Parent converts invalid JSON into the existing blocked result.
    return result.score == assessment.get("score") and not (
        result.verdict == "ready" and assessment.get("ready") is not True
    )


def execute_crew_process(
    request: str,
    settings: AISettings,
    *,
    worker: Callable[[Connection, str, AISettings, str], None] = _crew_worker,
) -> str:
    """Return the child result or stop and reap it after a bounded wait.

    This stops the owned Python worker, not arbitrary independently spawned
    processes or a remote provider request already received. Those effects
    require their own cancellation and reconciliation.
    """
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    trace_dir = tempfile.TemporaryDirectory(prefix="worktrack-crew-")
    process = context.Process(
        target=worker, args=(child, request, settings, trace_dir.name)
    )
    started = time.monotonic()
    try:
        process.start()
        child.close()
        remaining = max(
            0.0, settings.crew_timeout_seconds - (time.monotonic() - started)
        )
        if not parent.poll(remaining):
            raise CrewTimeoutError(
                f"Crew не завершился за {settings.crew_timeout_seconds} с; "
                "выполняется остановка локального процесса; "
                "удалённый вызов мог продолжиться."
            )
        try:
            status, value = parent.recv()
        except EOFError as error:
            raise CrewWorkerError("Процесс Crew завершился без результата.") from error
        if status == "tool_missing":
            raise CrewWorkerError("Crew не вызвал обязательный инструмент оценки.")
        if status == "tool_conflict":
            raise CrewWorkerError("Результат Crew противоречит оценке инструмента.")
        if status != "ok" or not isinstance(value, str):
            raise CrewWorkerError("Ошибка выполнения Crew; проверьте настройки модели.")
        return value
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            process.join(timeout=0.25)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                raise CrewWorkerError("Не подтверждена остановка процесса Crew.")
            process.close()
        trace_dir.cleanup()
