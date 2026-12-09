"""Preserve the historical package export in both Python import orders."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "imports",
    [
        "from ai.tools import assess_work_item as exported; "
        "from ai.tools.assess_work_item import assess_work_item as direct",
        "from ai.tools.assess_work_item import assess_work_item as direct; "
        "from ai.tools import assess_work_item as exported",
    ],
)
def test_assess_tool_export_remains_the_tool(imports):
    completed = subprocess.run(
        [sys.executable, "-c", imports + "; assert exported is direct"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_dir_does_not_load_crewai_and_assignment_is_respected():
    script = (
        "import sys, ai.tools as tools; "
        "assert 'assess_work_item' in dir(tools); "
        "assert 'crewai' not in sys.modules; "
        "marker=object(); tools.assess_work_item=marker; "
        "assert tools.assess_work_item is marker"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert completed.returncode == 0, completed.stderr
