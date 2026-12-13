import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _collect(*extra: str) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *extra, "tests/live"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_live_tests_not_collected_by_default():
    assert "test_live.py::" not in _collect()


def test_live_tests_collected_with_marker():
    out = _collect("-m", "live")
    assert "test_ac1_answer" in out
    assert "test_ac5_markers" in out
