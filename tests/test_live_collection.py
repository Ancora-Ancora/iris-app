import subprocess
import sys
from pathlib import Path

import pytest

from tests.live.credentials import PROVIDERS, has_credentials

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
    for module in ("test_live.py::", "test_live_loop.py::", "test_live_context.py::", "test_live_long_context.py::"):
        assert module not in result.stdout, _output(result)


def test_live_tests_collected_with_marker():
    result = _collect("-m", "live")
    assert result.returncode == 0, _output(result)
    names = (
        "test_ac1_answer",
        "test_ac5_markers",
        "test_structured_answer",
        "test_forced_correction",
        "test_tool_asked_for",
        "test_denied_message",
    )
    for name in names:
        assert name in result.stdout, _output(result)
        for provider in ("openai", "anthropic"):
            assert f"{name}[{provider}]" in result.stdout, _output(result)
    for name in ("test_two_step_task", "test_denied_message"):
        for provider in ("openai", "anthropic"):
            assert f"test_live_loop.py::{name}[{provider}]" in result.stdout, _output(result)
    for provider in ("openai", "anthropic"):
        assert (
            f"test_live_context.py::test_detail_in_archived_result[{provider}]" in result.stdout
        ), _output(result)
        assert (
            f"test_live_long_context.py::test_long_conversation_with_a_tight_budget[{provider}]"
            in result.stdout
        ), _output(result)


@pytest.mark.parametrize(
    ("provider", "environ", "env_text", "make_profile_dir", "expected"),
    [
        ("openai", {"OPENAI_API_KEY": "k"}, "", False, True),
        ("openai", {}, "OPENAI_API_KEY=k\n", False, True),
        ("openai", {}, "", False, False),
        ("anthropic", {"ANTHROPIC_API_KEY": "k"}, "", False, True),
        ("anthropic", {"ANTHROPIC_AUTH_TOKEN": "t"}, "", False, True),
        ("anthropic", {}, "ANTHROPIC_AUTH_TOKEN=t\n", False, False),
        ("anthropic", {}, "ANTHROPIC_API_KEY=k\n", False, True),
        ("anthropic", {}, "", True, True),
        ("anthropic", {}, "", False, False),
        ("anthropic", {}, "ANTHROPIC_API_KEY=\n", False, False),
        ("other", {"OPENAI_API_KEY": "k"}, "", True, False),
    ],
)
def test_has_credentials(tmp_path, provider, environ, env_text, make_profile_dir, expected):
    home = tmp_path / "home"
    home.mkdir()
    if make_profile_dir:
        (home / ".config" / "anthropic").mkdir(parents=True)
    env_file = tmp_path / ".env"
    if env_text:
        env_file.write_text(env_text, encoding="utf-8")
    assert has_credentials(provider, environ, env_file, home) is expected


def test_providers():
    assert PROVIDERS == ("openai", "anthropic")
