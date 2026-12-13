"""Live tests against the real model. Run with `python -m pytest -m live`."""

import subprocess
import sys

import pytest

from iris.config import PROJECT_ROOT, load_settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        load_settings(env_file=PROJECT_ROOT / ".env").api_key is None,
        reason="OPENAI_API_KEY not set",
    ),
]

QUESTION = "Chi sei?"


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "iris.llm_hello", *args, QUESTION],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )


def _output(*results: subprocess.CompletedProcess) -> str:
    return "\n".join(f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}" for r in results)


def test_ac1_answer():
    result = _run("--verbose")
    print(result.stderr)
    assert result.returncode == 0, _output(result)
    assert result.stdout.strip(), _output(result)


def test_ac5_markers():
    first = _run("--identity", "tests/fixtures/identity_a.md")
    second = _run("--identity", "tests/fixtures/identity_b.md")
    assert first.returncode == 0 and second.returncode == 0, _output(first, second)
    assert "PERSONALE" in first.stdout, _output(first)
    assert "UFFICIO" in second.stdout, _output(second)
