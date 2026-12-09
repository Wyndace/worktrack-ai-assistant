"""Guard: the fast test suite must not import CrewAI or touch the network."""

import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).parent


def test_tests_do_not_import_crewai() -> None:
    offenders = [
        path.name
        for path in TESTS_DIR.glob("test_*.py")
        if "crewai" in path.read_text(encoding="utf-8")
        and path.name != Path(__file__).name
    ]

    assert offenders == [], f"tests/ must not import CrewAI: {offenders}"


def test_tool_modules_import_without_crewai() -> None:
    script = (
        "import sys;"
        "import ai.tools, ai.contract, ai.tools.rag_pipeline;"
        "sys.exit(1 if 'crewai' in sys.modules else 0)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert completed.returncode == 0, completed.stderr
