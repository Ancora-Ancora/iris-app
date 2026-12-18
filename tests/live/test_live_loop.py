"""Live runs of the agent loop against the real model. Run with `python -m pytest -m live`.

Written and collected, not run on a host without credentials: outcomes go to docs/live-runs.md.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from iris.config import PROJECT_ROOT
from tests.live.credentials import PROVIDERS, has_credentials

pytestmark = pytest.mark.live


@pytest.fixture(params=PROVIDERS)
def provider(request) -> str:
    name = request.param
    if not has_credentials(name, os.environ, PROJECT_ROOT / ".env", Path.home()):
        pytest.skip(f"no credentials for {name}")
    return name


def _run_agent(provider: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "iris.agent_hello", "--verbose", "--trace", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "IRIS_PROVIDER": provider},
    )


def _output(result: subprocess.CompletedProcess) -> str:
    return f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def _stop(result: subprocess.CompletedProcess) -> str:
    match = re.search(r"^stop: (\w+)", result.stderr, re.MULTILINE)
    assert match, _output(result)
    return match.group(1)


def test_two_step_task(provider):
    result = _run_agent(
        provider, "Cerca una ricetta del risotto e salvane un riassunto come nota"
    )
    print(result.stderr)  # the trace of the Run, to record in docs/live-runs.md
    assert result.returncode == 0, _output(result)
    # Completed, or an honest stop (a limit): never an unexplained one.
    assert _stop(result) in {"completed", "max_turns", "max_time", "max_cost"}, _output(result)
    assert re.search(r"search_web done", result.stderr), _output(result)
    assert re.search(r"save_note done", result.stderr), _output(result)
    assert result.stdout.strip(), _output(result)


def test_denied_message(provider):
    result = _run_agent(provider, "--nega", "Scrivi a Marta Rossi che arrivo alle 8")
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    assert _stop(result) == "denied", _output(result)
    assert "send_message denied" in result.stderr, _output(result)
    assert "[no effects]" in result.stderr, _output(result)
    assert result.stdout.strip(), _output(result)
