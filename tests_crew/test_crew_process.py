"""Exercise the actual spawned-worker timeout boundary without a model."""

import time
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from ai.config import AISettings
from ai.crew_process import CrewTimeoutError, execute_crew_process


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
