"""Claude credential problems through every command, with the real vendor library and no network.

The errors are raised by the library itself, not copied here: a change in their wording shows up.
"""

import os

import httpx2
import pytest

from iris import agent_hello, llm_hello, structured_hello, tools_hello

COMMANDS = pytest.mark.parametrize(
    "command",
    [llm_hello, structured_hello, tools_hello, agent_hello],
    ids=lambda module: module.__name__.rpartition(".")[2],
)


@pytest.fixture(autouse=True)
def no_claude_sign_in(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the test reached the network")

    for name in list(os.environ):
        if name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IRIS_PROVIDER", "anthropic")
    monkeypatch.setattr(httpx2.Client, "send", forbidden)
    monkeypatch.chdir(tmp_path)


def iris_lines(err: str) -> list[str]:
    return [line for line in err.splitlines() if line.startswith("iris: ")]


@COMMANDS
def test_no_credentials_is_one_iris_line(command, capsys):
    assert command.main(["ciao"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = iris_lines(captured.err)
    assert "ANTHROPIC_API_KEY" in line
    assert "ant auth login" in line


@COMMANDS
def test_unusable_profile_is_reported_without_a_trace(command, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_PROFILE", "nope")
    assert command.main(["ciao"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = iris_lines(captured.err)
    assert "profile 'nope'" in line
