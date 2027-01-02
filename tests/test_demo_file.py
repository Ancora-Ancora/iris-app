"""The demo of the file Tools and of the Plan: no key, no network, a temporary Workspace."""

import re
import socket
import tempfile

import pytest

from iris import demo_file
from iris.workspace.workspace import Workspace

_TITLES = (
    "=== 1. a file is created",
    "=== 2. a replacement, denied",
    "=== 3. a replacement, approved",
    "=== 4. a deletion, approved",
    "=== 5. a path that leads outside",
    "=== 6. a task with its plan",
)


@pytest.fixture
def sections(monkeypatch, capsys, tmp_path):
    """The output of the demo, one text for each of its situations; nothing is left behind."""
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(socket.socket, "connect", lambda *given: pytest.fail("the network is used"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    assert demo_file.main([]) == 0
    out = capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
    at = [out.index(title) for title in _TITLES]
    assert at == sorted(at)
    return [out[start:end] for start, end in zip(at, [*at[1:], len(out)])]


def _held(section, name):
    """The lines shown under each `<name> holds:`."""
    return [
        [line.strip() for line in block.splitlines()]
        for block in re.findall(rf"^{re.escape(name)} holds:\n((?:    .*\n)+)", section, re.M)
    ]


def test_only_a_replacement_and_a_deletion_ask(sections):
    assert [section.count("question:\n") for section in sections] == [0, 1, 1, 1, 0, 0]
    assert [re.findall(r"^simulated answer: (\w+)$", s, re.M) for s in sections[1:4]] == [["no"], ["yes"], ["yes"]]
    for section, asked in zip(sections[1:4], ("replaces", "replaces", "deletes")):
        assert f"{asked} lista.md (" in section


def test_the_file_after_each_question(sections):
    created, denied, approved, deleted = sections[:4]
    (first,) = _held(created, "lista.md")
    assert "write_file done" in created
    assert "write_file denied" in denied and _held(denied, "lista.md") == [first]
    (new,) = _held(approved, "lista.md")
    assert "write_file done" in approved and new != first
    # The new text is shown in the question, before it is in the file.
    assert f"| {new[-1]}" in approved
    assert "delete_file done" in deleted and "lista.md is not there" in deleted


def test_a_path_outside_is_refused(sections):
    outside = sections[4]
    assert "write_file failed" in outside and "not a path of the workspace" in outside
    assert "../fuori.md is not there" in outside


def test_the_plan_at_each_update_and_the_document(sections):
    task = sections[5]
    plans = [re.findall(r"\((da fare|in corso|fatto)\)$", "\n".join(p), re.M) for p in _held(task, "plan.md")]
    assert plans == [
        ["in corso", "da fare", "da fare"],
        ["fatto", "in corso", "da fare"],
        ["fatto", "fatto", "in corso"],
        ["fatto", "fatto", "fatto"],
    ]
    assert task.index("crea_documento done") < task.index("stop: completed")
    assert "riepilogo-marzo.pdf" in task


def test_the_files_of_the_owner_are_not_touched(monkeypatch, capsys):
    mine = Workspace.for_user("local")
    mine.create("lista.md", b"mine")
    before = {path: path.read_bytes() for path in mine.folder.iterdir()}
    assert demo_file.main([]) == 0
    assert {path: path.read_bytes() for path in mine.folder.iterdir()} == before


def test_it_takes_no_argument(capsys):
    with pytest.raises(SystemExit) as stopped:
        demo_file.main(["altro"])
    assert stopped.value.code == 2
