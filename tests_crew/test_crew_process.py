"""Exercise the actual spawned-worker timeout boundary without a model."""

import time
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from ai.config import AISettings
from ai.crew_process import (
    CrewTimeoutError,
    CrewWorkerError,
    _has_successful_assessment,
    execute_crew_process,
)


def slow_worker(connection: Connection, request: str, settings: AISettings) -> None:
    time.sleep(3)
    Path(request).write_text("finished", encoding="utf-8")
    connection.send(("ok", "too late"))
    connection.close()


def successful_worker(
    connection: Connection, request: str, settings: AISettings
) -> None:
    connection.send(("ok", request))
    connection.close()


def missing_tool_worker(
    connection: Connection, request: str, settings: AISettings
) -> None:
    connection.send(("tool_missing", ""))
    connection.close()


def test_model_self_report_does_not_replace_observed_tool_call(tmp_path: Path) -> None:
    trace = tmp_path / "tool.jsonl"
    assert not _has_successful_assessment(trace)
    trace.write_text(
        '{"event":"tool_called","tool":"assess_work_item",'
        '"output":{"status":"error"}}\n',
        encoding="utf-8",
    )
    assert not _has_successful_assessment(trace)
    trace.write_text(
        '{"event":"tool_called","tool":"assess_work_item","output":{"status":"ok"}}\n',
        encoding="utf-8",
    )
    assert _has_successful_assessment(trace)


def test_missing_required_tool_produces_readable_error() -> None:
    with pytest.raises(CrewWorkerError, match="не вызвал"):
        execute_crew_process(
            "task", AISettings(_env_file=None), worker=missing_tool_worker
        )


def test_owned_worker_is_stopped_and_reaped_at_timeout(tmp_path: Path) -> None:
    marker = tmp_path / "finished"
    settings = AISettings(_env_file=None).model_copy(update={"crew_timeout_seconds": 1})
    started = time.monotonic()
    with pytest.raises(CrewTimeoutError):
        execute_crew_process(str(marker), settings, worker=slow_worker)
    elapsed = time.monotonic() - started
    assert elapsed < 2.8
    time.sleep(3.2)
    assert not marker.exists()


def test_completed_worker_returns_its_result() -> None:
    settings = AISettings(_env_file=None)
    assert execute_crew_process("ok", settings, worker=successful_worker) == "ok"
