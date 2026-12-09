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
