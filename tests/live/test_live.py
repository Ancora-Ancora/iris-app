"""Live tests against the real model. Run with `python -m pytest -m live`."""

import os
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


QUESTION = "Chi sei?"


def _run(provider: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "iris.llm_hello", *args, QUESTION],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "IRIS_PROVIDER": provider},
    )


def _output(*results: subprocess.CompletedProcess) -> str:
    return "\n".join(f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}" for r in results)


def test_ac1_answer(provider):
    result = _run(provider, "--verbose")
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    assert result.stdout.strip(), _output(result)


def test_ac5_markers(provider):
    first = _run(provider, "--identity", "tests/fixtures/identity_a.md")
    second = _run(provider, "--identity", "tests/fixtures/identity_b.md")
    assert first.returncode == 0 and second.returncode == 0, _output(first, second)
    assert "PERSONALE" in first.stdout, _output(first)
    assert "UFFICIO" in second.stdout, _output(second)
