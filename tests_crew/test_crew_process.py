"""Exercise the actual spawned-worker timeout boundary without a model."""

import time
from multiprocessing.connection import Connection
from pathlib import Path

import pytest

from ai.config import AISettings
from ai.crew_process import (
    CrewTimeoutError,
    CrewWorkerError,
    _assessment_agrees_with_result,
    _crew_worker,
    _successful_assessment,
    execute_crew_process,
)


def slow_worker(
    connection: Connection, request: str, settings: AISettings, trace_dir: str
) -> None:
    (Path(trace_dir) / "tool.jsonl").write_text("synthetic trace", encoding="utf-8")
    time.sleep(3)
    Path(request).write_text("finished", encoding="utf-8")
    connection.send(("ok", "too late"))
    connection.close()


def successful_worker(
    connection: Connection, request: str, settings: AISettings, trace_dir: str
) -> None:
    connection.send(("ok", request))
    connection.close()


def missing_tool_worker(
    connection: Connection, request: str, settings: AISettings, trace_dir: str
) -> None:
    connection.send(("tool_missing", ""))
    connection.close()


def test_model_self_report_does_not_replace_observed_tool_call(tmp_path: Path) -> None:
    trace = tmp_path / "tool.jsonl"
    assert _successful_assessment(trace) is None
    trace.write_text(
        '{"event":"tool_called","tool":"assess_work_item",'
        '"output":{"status":"error"}}\n',
        encoding="utf-8",
    )
    assert _successful_assessment(trace) is None
    trace.write_text(
        '{"event":"tool_called","tool":"assess_work_item","output":{"status":"ok"}}\n',
        encoding="utf-8",
    )
    assert _successful_assessment(trace) is not None


def test_output_cannot_contradict_observed_readiness_or_score() -> None:
    assessment = {"score": 20, "ready": False}
    valid = '{"verdict":"needs_rework","score":20,"summary":"Incomplete"}'
    wrong_score = '{"verdict":"needs_rework","score":100,"summary":"Incomplete"}'
    false_ready = '{"verdict":"ready","score":20,"summary":"Ready"}'
    assert _assessment_agrees_with_result(assessment, valid)
    assert not _assessment_agrees_with_result(assessment, wrong_score)
    assert not _assessment_agrees_with_result(assessment, false_ready)
    assert _assessment_agrees_with_result(assessment, "invalid JSON")


def test_worker_observes_actual_tool_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ai.run_crew as run_crew_module
    from ai.tools.crew_tools import assess_work_item

    class TestCrew:
        def kickoff(self) -> str:
            assess_work_item.run(work_item_json='{"title":"example"}')
            return "result"

    class TestConnection:
        sent: tuple[str, str] | None = None

        def send(self, value: tuple[str, str]) -> None:
            self.sent = value

        def close(self) -> None:
            pass

    monkeypatch.setenv("WORKTRACK_TRACE_FILE", "unused-original")
    monkeypatch.setattr(run_crew_module, "build_crew", lambda *a, **k: TestCrew())
    conn = TestConnection()
    _crew_worker(conn, "request", AISettings(_env_file=None), str(tmp_path))  # type: ignore[arg-type]
    assert conn.sent == ("ok", "result")


def test_worker_rejects_a_model_result_conflicting_with_the_real_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import ai.run_crew as run_crew_module
    from ai.tools.crew_tools import assess_work_item

    class TestCrew:
        def kickoff(self) -> str:
            assess_work_item.run(work_item_json='{"title":"example"}')
            return '{"verdict":"ready","score":100,"summary":"Ready"}'

    class TestConnection:
        sent: tuple[str, str] | None = None

        def send(self, value: tuple[str, str]) -> None:
            self.sent = value

        def close(self) -> None:
            pass

    monkeypatch.setenv("WORKTRACK_TRACE_FILE", "unused-original")
    monkeypatch.setattr(run_crew_module, "build_crew", lambda *a, **k: TestCrew())
    conn = TestConnection()
    _crew_worker(conn, "request", AISettings(_env_file=None), str(tmp_path))  # type: ignore[arg-type]
    assert conn.sent == ("tool_conflict", "")


def test_missing_required_tool_produces_readable_error() -> None:
    with pytest.raises(CrewWorkerError, match="не вызвал"):
        execute_crew_process(
            "task", AISettings(_env_file=None), worker=missing_tool_worker
        )


def test_owned_worker_is_stopped_and_reaped_at_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai.crew_process as crew_process

    monkeypatch.setattr(crew_process.tempfile, "tempdir", str(tmp_path))
    marker = tmp_path / "finished"
    settings = AISettings(_env_file=None).model_copy(update={"crew_timeout_seconds": 1})
    started = time.monotonic()
    with pytest.raises(CrewTimeoutError):
        execute_crew_process(str(marker), settings, worker=slow_worker)
    elapsed = time.monotonic() - started
    assert elapsed < 2.8
    time.sleep(3.2)
    assert not marker.exists()
    assert list(tmp_path.glob("worktrack-crew-*")) == []


def test_completed_worker_returns_its_result() -> None:
    settings = AISettings(_env_file=None)
    assert execute_crew_process("ok", settings, worker=successful_worker) == "ok"
