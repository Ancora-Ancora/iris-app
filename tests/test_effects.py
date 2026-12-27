from pathlib import Path

import pytest

import iris.agent_hello
import iris.chat
import iris.web.__main__
from iris.config import PROJECT_ROOT
from iris.effects import print_documents, print_effects, turn_line
from iris.harness.tool_turn import DENIED
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import Turn
from iris.schemas.tools import ToolResult


def turn(calls, results):
    return Turn(2, calls, results, None, Usage(1, 1), "tool_calls")


def test_answer_turn():
    assert turn_line(Turn(3, [], [], "hi", Usage(1, 1), "stop")) == "turn 3: answer"


def test_done_denied_failed_and_not_run_statuses():
    calls = [ToolCall("a", "search_web", "{}"), ToolCall("b", "send_message", "{}"),
             ToolCall("c", "save_note", "{}"), ToolCall("d", "recall", "{}")]
    results = [ToolResult("a", "ok", None), ToolResult("b", "", DENIED),
               ToolResult("c", "", "boom")]
    line = turn_line(turn(calls, results))
    assert line == (
        "turn 2: search_web done, send_message denied, save_note failed, recall not run"
    )


def test_tool_name_is_one_line():
    call = ToolCall("a", "bad\nname", "{}")
    assert turn_line(turn([call], [ToolResult("a", "ok", None)])) == "turn 2: bad name done"


NOTHING = {"notes": [], "reminders": [], "messages": []}
NOTED = {**NOTHING, "notes": [{"id": "note-3", "content": "Buy milk"}]}
HEADER = "[documents created, real files on this computer]\n"
DOCUMENTS = [Path("/data/lavoro/riepilogo.pdf"), Path("/data/lavoro/due\nrighe.docx")]
LISTED = HEADER + "  /data/lavoro/riepilogo.pdf\n  /data/lavoro/due righe.docx\n"
SIMULATED = "[effects, simulated and not kept]\n  note note-3: Buy milk\n"


@pytest.mark.parametrize(
    "after, documents, said",
    [
        (NOTED, [], SIMULATED),
        (NOTHING, DOCUMENTS, LISTED),
        (NOTED, DOCUMENTS, SIMULATED + LISTED),
        (NOTHING, [], "[no effects]\n"),
    ],
)
def test_effects_and_documents(capsys, after, documents, said):
    print_effects(NOTHING, after, documents=documents)
    assert capsys.readouterr().err == said


@pytest.mark.parametrize("name", ["riepilogo  di  marzo.pdf", "spesa\u00a0marzo.pdf", "famiglia 👩\u200d💻.pdf"])
def test_the_path_of_a_document_is_the_one_it_has(capsys, tmp_path, name):
    (tmp_path / name).write_bytes(b"x")
    print_documents([tmp_path / name])
    [shown] = capsys.readouterr().err.removeprefix(HEADER).splitlines()
    assert Path(shown.removeprefix("  ")).is_file()


def test_the_path_of_a_document_does_not_harm_the_terminal(capsys):
    print_documents([Path("/a\x1b[2J\nb\tc\r\u202ed\u2028e\udce8/x.pdf")])
    assert capsys.readouterr().err == HEADER + "  /a [2J b c  d e /x.pdf\n"


@pytest.mark.parametrize("command", [iris.agent_hello, iris.chat, iris.web.__main__])
def test_the_help_says_that_the_documents_are_real(capsys, command):
    with pytest.raises(SystemExit):
        command.main(["--help"])
    told = " ".join(capsys.readouterr().out.split())
    assert "actions are simulated, but the documents created are real files" in told


def test_the_readme_says_that_the_documents_are_real():
    readme = " ".join((PROJECT_ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "The actions are simulated, but the documents created are real files" in readme
    assert "The actions are simulated." not in readme
    assert "what was written in the memory, and the paths of the documents created" in readme


def test_no_documents_say_nothing(capsys):
    print_documents([])
    assert capsys.readouterr() == ("", "")
