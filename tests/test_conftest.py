import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from iris import config
from iris.harness import gateway
from tests.conftest import ENVIRONMENT_VARIABLES, _should_clean, clean_environment

# A program started by a test, told that the folder it starts in is the project.
READ_THE_KEY = (
    "from pathlib import Path; from iris import config; "
    "config.PROJECT_ROOT = Path({root!r}).resolve(); print(config.load_settings().api_key)"
)


def _child(folder, root):
    code = READ_THE_KEY.format(root=str(root))
    return subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)


def _node(*, live: bool):
    marker = object() if live else None
    return SimpleNamespace(get_closest_marker=lambda name: marker if name == "live" else None)


def test_live_tests_keep_the_real_environment():
    assert _should_clean(_node(live=True)) is False


def test_other_tests_get_a_clean_environment():
    assert _should_clean(_node(live=False)) is True


def test_environment_variables_are_absent_in_a_normal_test():
    assert set(ENVIRONMENT_VARIABLES) == {
        "OPENAI_API_KEY", "IRIS_MODEL", "IRIS_IDENTITY", "IRIS_MODE", "IRIS_PROVIDER",
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
        "IRIS_MAX_TURNS", "IRIS_MAX_SECONDS", "IRIS_MAX_TOKENS",
        "IRIS_CONTEXT_MAX_TOKENS", "IRIS_MAX_TOOL_RESULT_TOKENS",
        "IRIS_COMPACT_THRESHOLD", "IRIS_KEEP_RECENT", "IRIS_USER", "IRIS_BUDGET_MAX_TOKENS",
        "IRIS_BUDGET_MAX_COST", "IRIS_PRICES", "IRIS_EMBEDDING_MODEL", "IRIS_RETRIEVAL_MIN_SCORE",
        "IRIS_WEB_SEARCH", "IRIS_RULED_TABLES",
    }
    for name in ENVIRONMENT_VARIABLES:
        assert name not in os.environ


def test_fake_provider_fixture_registers_and_selects_fake(fake_provider):
    assert os.environ["IRIS_PROVIDER"] == "fake"
    assert "fake" in gateway._REGISTRY


def test_the_env_file_of_the_project_is_not_read(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=false-key\nIRIS_MODEL=wrong\n")
    settings = config.load_settings()
    assert settings.api_key is None and settings.model != "wrong"


def test_nor_by_the_programs_a_test_starts(tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=false-key\n")
    done = _child(tmp_path, tmp_path)
    assert (done.stdout, done.stderr) == ("None\n", "")


def test_another_env_file_is_read(monkeypatch, tmp_path):
    project, other = tmp_path / "project", tmp_path / "other"
    project.mkdir(), other.mkdir()
    (other / ".env").write_text("OPENAI_API_KEY=false-key\n")
    monkeypatch.setattr(config, "PROJECT_ROOT", project)
    monkeypatch.chdir(other)
    assert config.load_settings().api_key == "false-key"
    done = _child(other, project)
    assert (done.stdout, done.stderr) == ("false-key\n", "")


@pytest.mark.parametrize("live", [True, False])
def test_only_live_tests_read_the_env_file_of_the_project(live, monkeypatch, tmp_path_factory):
    puts = []
    fixture = clean_environment.__wrapped__
    monkeypatch.setitem(fixture.__globals__, "ignore", puts.append)
    request = SimpleNamespace(node=_node(live=live))
    with pytest.MonkeyPatch.context() as inner:
        fixture(request, inner, tmp_path_factory)
    assert len(puts) == (0 if live else 1)
