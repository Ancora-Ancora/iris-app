import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NOTHING_COLLECTED = 5


def _collect(*extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *extra, "tests/live"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _output(result: subprocess.CompletedProcess) -> str:
    return f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_live_tests_not_collected_by_default():
    result = _collect()
    assert result.returncode in (0, NOTHING_COLLECTED), _output(result)
    assert "test_live.py::" not in result.stdout, _output(result)


def test_live_tests_collected_with_marker():
    result = _collect("-m", "live")
    assert result.returncode == 0, _output(result)
    assert "test_ac1_answer" in result.stdout, _output(result)
    assert "test_ac5_markers" in result.stdout, _output(result)
