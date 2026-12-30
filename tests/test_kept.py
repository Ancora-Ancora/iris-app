"""The commands that keep: settings, two programs on one file, effects, /memory."""

import io
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from iris import agent_hello, chat
from iris.config import PROJECT_ROOT, ConfigError, load_settings
from iris.harness.database import Database, DatabaseError
from iris.harness.memory import MemoryStore
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness import gateway
from iris.kept import kept_in
from iris.schemas.memory import MemoryEntry
from iris.web import __main__ as web

MARK = "[memory: profile of the person"
KEPT = "[effects, simulated and kept on this computer]"
PROFILE = ("update_profile", {"preferences": {"città": "Valencia"}})
MEMORY = ("remember", {"content": "Visita dalla dentista il 3 marzo", "kind": "event"})
NOTE = ("save_note", {"content": "Latte"})


@pytest.fixture
def script(monkeypatch, registry_snapshot):
    def use(*steps):
        provider = ScriptedProvider(steps)
        gateway.register_provider("scripted", lambda settings: provider)
        monkeypatch.setenv("IRIS_PROVIDER", "scripted")
        return provider

    return use


def settings(tmp_path, **environ):
    return load_settings(environ=environ, env_file=tmp_path / "none")


def test_defaults_of_the_memory(tmp_path):
    s = settings(tmp_path)
    assert (s.db_path, s.user) == (PROJECT_ROOT / "data" / "iris.sqlite3", "local")
    done = subprocess.run(["git", "check-ignore", "-q", "data/iris.sqlite3"], cwd=PROJECT_ROOT)
    assert done.returncode == 0


def test_settings_of_the_memory(tmp_path):
    (tmp_path / ".env").write_text("IRIS_USER=anna\nIRIS_DB=a.sqlite3\n")
    s = load_settings(environ={"IRIS_DB": "~/b.sqlite3"}, env_file=tmp_path / ".env")
    assert (s.db_path, s.user) == (Path.home() / "b.sqlite3", "anna")


def test_first_request_of_another_program_holds_the_profile(script, capsys):
    script(calls(PROFILE), answer("Lo ricorderò."))
    assert agent_hello.main(["Vivo a Valencia"]) == 0
    provider = script(answer("A Valencia."))
    assert agent_hello.main(["Dove vivo?"]) == 0
    messages, _ = provider.requests[0]
    [profile] = [m for m in messages if m["content"].startswith(MARK)]
    assert "Valencia" in profile["content"] and len(provider.requests) == 1


def test_effects_that_are_kept(script, capsys):
    script(calls(PROFILE, MEMORY, NOTE), answer("Fatto."))
    agent_hello.main(["Fai"])
    lines = capsys.readouterr().err.splitlines()
    assert lines[lines.index(KEPT) + 1 :] == [
        "  note note-3: Latte",
        "  memory (event): Visita dalla dentista il 3 marzo",
        "  profile, preference: città = Valencia",
    ]
    script(answer("Ciao."))
    agent_hello.main(["Ciao"])
    assert "[no effects]" in capsys.readouterr().err


def test_chat_keeps_and_shows_the_memory(script, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("/memory\nVivo a Valencia\n/memory\n"))
    provider = script(calls(PROFILE, MEMORY), answer("Bene."))
    assert chat.main([]) == 0
    err = capsys.readouterr().err
    assert "the memory is empty" in err and KEPT in err
    shown = err.split("Valencia", 1)[0].splitlines()[-1]
    assert shown == "preference: città = "
    assert "event: Visita dalla dentista il 3 marzo" in err
    assert len(provider.requests) == 2


def test_chat_shows_the_latest_ten(script, monkeypatch, capsys):
    memory = MemoryStore(Database(Path(os.environ["IRIS_DB"])))
    for n in range(12):
        memory.remember(MemoryEntry(content=f"m{n}", kind="event", source="s"))
    monkeypatch.setattr(sys, "stdin", io.StringIO("/memory\n"))
    script(answer("x"))
    chat.main([])
    shown = [line.split()[-1] for line in capsys.readouterr().err.splitlines() if " event: " in line]
    assert shown == [f"m{n}" for n in range(11, 1, -1)]


@pytest.mark.parametrize("command", [lambda: chat.main([]), lambda: agent_hello.main(["a"])])
def test_file_that_is_not_a_memory(script, monkeypatch, capsys, tmp_path, command):
    path = tmp_path / "notes.txt"
    path.write_text("my notes, " * 20)
    monkeypatch.setenv("IRIS_DB", str(path))
    provider = script(answer("x"))
    assert command() == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ") and str(path) in err and err.count("\n") == 1
    assert path.read_text() == "my notes, " * 20 and provider.requests == []


def test_owners_of_two_programs(script, monkeypatch, capsys):
    script(calls(PROFILE, NOTE), answer("Fatto."))
    agent_hello.main(["Fai"])
    monkeypatch.setenv("IRIS_USER", "anna")
    provider = script(calls(NOTE), answer("x"))
    agent_hello.main(["Ciao"])
    assert not any(MARK in m["content"] for m in provider.requests[0][0])
    assert "note-3" in capsys.readouterr().err.split("[no effects]")[-1]


def test_the_mode_chosen_is_kept_for_its_owner(tmp_path):
    path = tmp_path / "iris.sqlite3"
    anna = kept_in(Database(path), "anna").choices
    assert anna.mode() is None
    anna.choose("professional")
    anna.choose("viaggio")
    again = Database(path)
    assert kept_in(again, "anna").choices.mode() == "viaggio"
    assert kept_in(again, "luca").choices.mode() is None


def test_a_file_from_before_the_choices_is_opened(tmp_path):
    path = tmp_path / "iris.sqlite3"
    MemoryStore(Database(path)).remember(MemoryEntry(content="m", kind="event", source="s"))
    with sqlite3.connect(path) as before:
        before.execute("DROP TABLE choices")
    kept = kept_in(Database(path))
    assert kept.choices.mode() is None and kept.memory.latest(1)[0].content == "m"
    kept.choices.choose("professional")
    assert kept.choices.mode() == "professional"


def test_choices_of_a_file_that_cannot_be_used():
    db = Database()
    db.close()
    with pytest.raises(DatabaseError):
        kept_in(db).choices.mode()
    with pytest.raises(DatabaseError):
        kept_in(db).choices.choose("professional")


def demo(*args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("IRIS_")}
    return subprocess.run(
        [sys.executable, "-m", "iris.demo_memoria", *args],
        capture_output=True, text=True, cwd=PROJECT_ROOT, env=env, timeout=60,
    )  # fmt: skip


def test_demo_of_three_conversations():
    done = demo()
    assert done.returncode == 0, done.stderr
    first, second, third = done.stdout.split("=== conversation ")[1:]
    assert "turn 1: update_profile done, remember done" in first
    assert "Valencia" in second and "turn 1: answer" in second
    assert "turn 1: recall done" in third and "dentista" in third
    path = Path(next(line for line in done.stdout.splitlines() if line.startswith("file: "))[6:])
    assert MemoryStore(Database(path)).get_profile("local").preferences["città"] == "Valencia"


def test_demo_of_the_limit():
    out = demo("selettiva").stdout
    whole, limited = (int(line.split("about ")[1].split()[0]) for line in out.splitlines() if "about " in line)
    assert limited * 5 < whole and out.count("  - ") == 3
    assert "recall of orari della farmacia: nothing found" in out


def test_demo_of_two_owners():
    out = demo("utenti").stdout
    assert "B recalls A's words: nothing found" in out
    assert "PermissionError" in out and out.count("Roma") == 1


def test_demo_refuses_an_unknown_scenario():
    assert demo("altro").returncode == 2


def test_blank_owner_is_a_configuration_error(script, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_USER", "  ")
    script(answer("x"))
    assert agent_hello.main(["a"]) == 1
    assert capsys.readouterr().err.startswith("iris: ")


def test_config_error_leaves_no_file(monkeypatch, tmp_path):
    monkeypatch.setenv("IRIS_PROVIDER", "nobody")
    assert agent_hello.main(["a"]) == 1
    assert not Path(os.environ["IRIS_DB"]).exists()


CHILD = """
import sys
from iris.harness.scripted import ScriptedProvider, answer, calls
import iris.agent_hello as command
steps = [calls(("update_profile", {"preferences": {"dieta": "vegana"}})), answer("Fatto.")]
class Reader(ScriptedProvider):
    def complete(self, messages, tools=None):
        return answer("vegana" if any("dieta = vegana" in m["content"] for m in messages) else "non so")
command.create_provider = lambda settings: Reader([]) if sys.argv[1] == "ask" else ScriptedProvider(steps)
sys.exit(command.main(["Cosa cucino?"]))
"""


def test_two_real_programs():
    def program(what):
        done = subprocess.run([sys.executable, "-c", CHILD, what], capture_output=True, text=True, cwd=PROJECT_ROOT)
        assert done.returncode == 0, done.stderr
        return done.stdout

    assert program("ask") == "non so\n"
    program("tell")
    assert program("ask") == "vegana\n"


def test_home_of_nobody_is_a_configuration_error(tmp_path):
    with pytest.raises(ConfigError, match="IRIS_DB"):
        settings(tmp_path, IRIS_DB="~no-such-user/x")


def test_web_with_a_file_that_is_not_a_memory(script, monkeypatch, capsys, tmp_path):
    (tmp_path / "a.txt").write_text("my notes, " * 20)
    monkeypatch.setenv("IRIS_DB", str(tmp_path / "a.txt"))
    script(answer("x"))
    assert web.main(["--port", "8799"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ") and err.count("\n") == 1
