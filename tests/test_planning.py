"""The Plan: `write_todos`, the file it writes, and the other Tools kept off it."""

import json
import subprocess
import sys

import pytest

from iris.harness.tool_turn import handle_calls
from iris.planning import todos
from iris.planning.todos import PLAN, Status, Todo, as_text, is_plan, read_plan, todos_of
from iris.schemas.effect import FileChange
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools import documents, files
from iris.tools.registry import ToolRegistry
from iris.workspace.workspace import Workspace
from tests.test_files_tools import Gate, tree

HEAD = "# Piano di IRIS, aggiornato da lei a ogni passo"


NOT_OURS = (
    "the plan.md of the workspace was not written by write_todos: it is the person's, and is left as it is; "
    "they can rename it so that you can write your plan"
)


def step(text, status="PENDING"):
    return {"text": text, "status": status}


THREE = [step("Leggi le bollette", "DONE"), step("Somma gli importi", "IN_PROGRESS"), step("Scrivi il riepilogo")]


@pytest.fixture
def ws(tmp_path):
    return Workspace.for_user("a", root=tmp_path / "files")


class Desk:
    """The nine Tools that see the Workspace, behind a gate that would say yes."""

    def __init__(self, ws) -> None:
        self.changes: list[FileChange] = []
        self.registry = ToolRegistry()
        for spec, fn in files.make(ws, self.changes.append):
            self.registry.register(spec, fn)
        self.registry.register(documents.SPEC, documents.make(ws, self.changes.append))
        self.registry.register(todos.SPEC, todos.make(ws, self.changes.append))
        self.gate = Gate(self.registry, True)

    def __call__(self, tool, **arguments):
        call = ToolCall("c", tool, json.dumps(arguments))
        (outcome,) = handle_calls([call], "tool_calls", self.registry, self.gate)
        assert "/files/" not in str(outcome.result.error)
        return outcome.result

    def plan(self, *steps):
        return self("write_todos", todos=list(steps))


def test_a_valid_list_is_written_and_nobody_is_asked(ws):  # AC21
    desk = Desk(ws)

    done = desk.plan(*THREE)

    assert json.loads(done.content) == {"created": "plan.md", "steps": 3, "done": 1}
    assert (ws.folder / PLAN).read_text("utf-8") == (
        f"{HEAD}\n- [x] Leggi le bollette (fatto)\n- [ ] Somma gli importi (in corso)\n"
        "- [ ] Scrivi il riepilogo (da fare)\n"
    )
    assert desk.gate.asked == [] and not done.approved
    assert todos.SPEC.risk is RiskLevel.SIDE_EFFECT


def test_the_next_list_takes_the_place_of_the_last_and_each_owner_has_one(ws, tmp_path):
    desk = Desk(ws)
    other = Workspace.for_user("b", root=tmp_path / "files")
    Desk(other).plan(step("di un altro"))
    desk.plan(step("primo", "DONE"))

    done = Desk(Workspace.for_user("a", root=tmp_path / "files"))
    said = done.plan(step("secondo"))

    assert json.loads(said.content) == {"changed": "plan.md", "steps": 1, "done": 0}
    assert read_plan((ws.folder / PLAN).read_text("utf-8")) == [Todo("secondo", Status.PENDING)]
    assert read_plan((other.folder / PLAN).read_text("utf-8")) == [Todo("di un altro", Status.PENDING)]
    assert desk.gate.asked == done.gate.asked == []


def test_each_file_is_told_as_created_and_then_changed(ws):
    desk = Desk(ws)

    desk.plan(*THREE)
    desk.plan(step("uno"))

    assert desk.changes == [FileChange(what, ws.folder / PLAN) for what in ("created", "changed")]


HARD = [
    Todo("[ ] non una casella [x]", Status.PENDING),
    Todo("**grassetto** e *corsivo* (in corso)", Status.DONE),
    Todo("aspetta (in corso)", Status.PENDING),
    Todo("- [x] finto (fatto)", Status.IN_PROGRESS),
    Todo("a\tcapo", Status.DONE),
]


def test_every_text_and_state_is_read_back(ws):
    desk = Desk(ws)

    desk.plan(*(step(f"  {todo.text} \n", todo.status) for todo in HARD))

    written = (ws.folder / PLAN).read_text("utf-8")
    assert written == as_text(HARD) and read_plan(written) == HARD
    assert read_plan("\ufeff" + written.replace("\n", "\r\n")) == HARD


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# Il mio piano\n- [ ] a (da fare)\n",
        f"{HEAD}\n",
        f"{HEAD}\n- [ ] a (da fare)\nuna nota\n",
        f"{HEAD}\n- [x] a (da fare)\n",
    ],
)
def test_what_is_no_plan_of_iris(text):
    assert read_plan(text) is None


@pytest.mark.parametrize(
    "steps, why",
    [
        ([], "1 to 20 steps"),
        ([step(f"passo {n}") for n in range(21)], "1 to 20 steps"),
        ([step("   ")], "no visible character"),
        ([step("una\ndue")], "one line"),
        ([step("x" * 201)], "200 characters"),
        ([step("a", "IN_PROGRESS"), step("b", "IN_PROGRESS"), step("c")], "only one step"),
        ([step("a", "FATTO")], "must be one of PENDING, IN_PROGRESS, DONE"),
    ],
)
def test_a_list_that_cannot_be_a_plan_changes_nothing(ws, steps, why):  # AC21
    desk = Desk(ws)
    desk.plan(*THREE)
    before = tree(ws.folder)

    assert why in desk.plan(*steps).error
    assert tree(ws.folder) == before and len(desk.changes) == 1
    assert todos_of({"todos": steps}) is None


def test_the_limits_themselves_are_a_plan(ws):
    steps = [step(f" {n:02}{'x' * 198} ") for n in range(20)]
    assert Desk(ws).plan(*steps).error is None
    assert len(read_plan((ws.folder / PLAN).read_text("utf-8"))) == 20


def test_the_steps_of_the_arguments():
    assert todos_of({"todos": THREE}) == [Todo(s["text"], Status(s["status"])) for s in THREE]
    for arguments in (None, [], {}, {"todos": None}, {"todos": "a"}, {"todos": [1]}, {"todos": [{"text": 1}]},
                      {"todos": [step("a", [])]}, {"todos": [step(" ")]}):  # fmt: skip
        assert todos_of(arguments) is None


NAMES = ["plan.md", "Plan.MD", "./plan.md", "plan.md.", "PLAN.md "]


@pytest.mark.parametrize("name", NAMES)
def test_no_other_tool_writes_the_plan(ws, name):
    desk = Desk(ws)
    desk.plan(*THREE)
    before = tree(ws.folder)

    for done in (
        desk("write_file", path=name, content="mio"),
        desk("edit_file", path=name, old="Somma", new="Sottrai"),
        desk("delete_file", path=name),
    ):
        assert "write_todos" in done.error

    assert is_plan(name) and tree(ws.folder) == before and desk.gate.asked == [] and len(desk.changes) == 1


def test_the_name_is_refused_before_there_is_a_plan(ws):
    assert "write_todos" in Desk(ws)("write_file", path="Plan.md", content="mio").error
    assert not ws.folder.exists()


@pytest.mark.parametrize("folder", ["plan.md", "Plan.MD", "./plan.md", "plan.md.", "plan.md/sub"])
def test_no_other_tool_makes_a_folder_with_the_name_of_the_plan(ws, folder):
    desk = Desk(ws)

    for done in (
        desk("write_file", path=f"{folder}/x.md", content="mio"),
        desk("crea_documento", markdown="# Mio", formato="pdf", nome=f"{folder}/x"),
    ):
        assert "write_todos" in done.error

    assert not ws.folder.exists() and desk.gate.asked == []
    assert desk.plan(*THREE).error is None


def test_a_folder_of_the_person_with_the_name_of_the_plan_is_still_used(ws):
    desk = Desk(ws)
    desk("write_file", path="a.md", content="x")
    (ws.folder / "plan.md").mkdir()
    (ws.folder / "plan.md" / "x.md").write_text("della persona")

    assert desk("edit_file", path="plan.md/x.md", old="della", new="di una").error is None
    assert desk("write_file", path="plan.md/x.md", content="nuovo").error is None
    assert desk("delete_file", path="plan.md/x.md").error is None


def test_the_plan_is_read_and_the_same_name_elsewhere_is_free(ws):
    """After a compaction or a Restart the file alone has every step as last written."""
    desk = Desk(ws)
    desk.plan(*THREE)
    desk.plan(*[{**s, "status": "DONE"} for s in THREE])

    said = desk("read_file", path="plan.md").content

    assert all(f"- [x] {s['text']} (fatto)" in said for s in THREE)
    assert desk("write_file", path="sub/plan.md", content="mio").error is None
    assert desk("edit_file", path="sub/plan.md", old="mi", new="tu").error is None
    assert desk("delete_file", path="sub/plan.md").error is None
    assert not is_plan("sub/plan.md") and not is_plan("piano.md")


def _file(path):
    path.write_text("la mia lista\n")


def _not_text(path):
    path.write_bytes(b"\xff\x00")


def _link(path):
    path.with_name("mio.md").write_text(f"{HEAD}\n- [ ] a (da fare)\n")
    path.symlink_to("mio.md")


def _nowhere(path):
    path.symlink_to("manca.md")


@pytest.mark.parametrize("make", [_file, _not_text, _link, _nowhere, lambda path: path.mkdir()])
def test_what_the_person_has_with_that_name_stays(ws, make):
    ws.folder.mkdir(parents=True)
    make(ws.folder / PLAN)
    desk = Desk(ws)
    before = tree(ws.folder)

    said = desk.plan(*THREE).error

    assert said == NOT_OURS
    assert tree(ws.folder) == before and desk.changes == [] and desk.gate.asked == []


def _too_large(path):
    path.write_text(f"{HEAD}\n" + "x" * 1_000_000)


def _leads_outside(path):
    path.symlink_to("/dev/null")


@pytest.mark.parametrize("make", [_too_large, _leads_outside])
def test_what_is_too_large_or_leads_outside_is_no_plan_of_iris_either(ws, make):
    ws.folder.mkdir(parents=True)
    make(ws.folder / PLAN)
    desk = Desk(ws)
    before = tree(ws.folder)

    assert desk.plan(*THREE).error == NOT_OURS
    assert tree(ws.folder) == before and desk.changes == []


def test_a_plan_that_appears_meanwhile_asks_to_call_again(ws, monkeypatch):
    ws.folder.mkdir(parents=True)
    (ws.folder / PLAN).write_text("la mia lista\n")
    monkeypatch.setattr(ws, "look", lambda path: None)  # it was not there when looked for
    desk = Desk(ws)

    said = desk.plan(*THREE).error

    assert said == "a plan.md appeared in the workspace meanwhile, and nothing is replaced: call write_todos again"
    assert (ws.folder / PLAN).read_text("utf-8") == "la mia lista\n" and desk.changes == []


def test_a_plan_of_iris_saved_by_a_windows_editor_is_rewritten(ws):
    ws.folder.mkdir(parents=True)
    (ws.folder / PLAN).write_bytes(f"\ufeff{HEAD}\r\nuna nota\r\n".encode())

    assert Desk(ws).plan(step("a")).error is None
    assert (ws.folder / PLAN).read_text("utf-8") == f"{HEAD}\n- [ ] a (da fare)\n"


def test_every_tool_on_the_read_only_view(ws):  # AC9, AC20
    Desk(ws).plan(*THREE)
    ws.create("appunti.md", b"bolletta\n")
    desk = Desk(ws.read_only())
    before = tree(ws.folder)

    for tool, arguments in (
        ("ls", {}),
        ("glob", {"pattern": "*"}),
        ("grep", {"text": "bolletta"}),
        ("read_file", {"path": "plan.md"}),
    ):
        assert desk(tool, **arguments).error is None
    for tool, arguments in (
        ("write_file", {"path": "appunti.md", "content": "x"}),
        ("edit_file", {"path": "appunti.md", "old": "boll", "new": "x"}),
        ("delete_file", {"path": "appunti.md"}),
        ("crea_documento", {"markdown": "x", "formato": "pdf", "nome": "r"}),
        ("write_todos", {"todos": THREE}),
    ):
        assert "can only be read" in desk(tool, **arguments).error

    assert tree(ws.folder) == before and desk.changes == [] and desk.gate.asked == []


def test_the_description_says_when_to_plan():
    said = todos.SPEC.description
    for rule in (
        "before the first action of a task of more than two",
        "not for one or two",
        "one step IN_PROGRESS",
        "only after the outcome of its action",
        "in the same answer as the next action",
        "read plan.md again after a summary or a Restart",
    ):
        assert rule in said


def test_the_plan_does_not_load_the_tools():
    """The file Tools and the registry's package load it: the other way round would be a cycle."""
    code = "import sys, iris.planning.todos; assert not [m for m in sys.modules if m.startswith('iris.tools')]"
    subprocess.run([sys.executable, "-c", code], check=True)
