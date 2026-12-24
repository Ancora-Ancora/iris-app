import ast
import pathlib

from iris.gates.approval import ApprovalGate
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.run import StopReason
from iris.tools import build_registry

from tests.test_loop import START

SEARCH = ("search_web", {"query": "iris"})
RECALL = ("recall", {"query": "iris"})
REQUEST = "find out about iris"


def run_with(steps, **limits):
    registry = build_registry(Store())
    provider = ScriptedProvider(steps)
    controller = TurnController(clock=FakeClock(START), **limits)
    loop = AgentLoop(
        provider, registry, ApprovalGate(registry, lambda description: True),
        ContextManager("You are IRIS."),
        controller=controller,
    )
    return loop.run(REQUEST)


def proposed_names(run):
    return [[c.name for c in turn.proposed_calls] for turn in run.turns]


def ran(run):
    return [[(r.call_id, r.error) for r in turn.results] for turn in run.turns]


def test_same_request_different_proposals_run_each_models_tools():
    first = run_with([calls(SEARCH), answer("done")])
    second = run_with([calls(RECALL), calls(SEARCH), answer("done")])
    assert proposed_names(first) == [["search_web"], []]
    assert proposed_names(second) == [["recall"], ["search_web"], []]
    assert first.stop_reason is StopReason.COMPLETED
    assert second.stop_reason is StopReason.COMPLETED
    for run in (first, second):
        for turn in run.turns:
            assert [r.call_id for r in turn.results] == [c.id for c in turn.proposed_calls]
        assert all(error is None for turn in ran(run) for _, error in turn)
        assert run.final_message == "done"


def assert_stopped_at_four_turns(run):
    assert run.stop_reason is StopReason.MAX_TURNS
    assert len(run.turns) == 4
    assert run.final_message.startswith("I stopped before finishing")
    assert "What happened:" in run.final_message
    lines = run.final_message.split("What happened:\n")[1].splitlines()
    assert lines == [f"{c.name}: done" for t in run.turns for c in t.proposed_calls]


def test_model_repeating_the_same_call_stops_at_max_turns():
    run = run_with([calls(SEARCH) for _ in range(4)], max_turns=4)
    assert proposed_names(run) == [["search_web"]] * 4
    assert_stopped_at_four_turns(run)


def test_model_alternating_two_calls_stops_at_max_turns():
    run = run_with([calls(SEARCH), calls(RECALL), calls(SEARCH), calls(RECALL)], max_turns=4)
    assert proposed_names(run) == [["search_web"], ["recall"]] * 2
    assert_stopped_at_four_turns(run)


def _read(function, name):
    return [n for n in ast.walk(function) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]


def test_the_request_is_only_passed_on():
    """No rule on what the person asked: its text goes to the Context and to the framework, and nowhere else."""
    harness = pathlib.Path(__file__).parent.parent / "iris" / "harness"
    [run] = [n for n in ast.walk(ast.parse((harness / "loop.py").read_text())) if isinstance(n, ast.FunctionDef) and n.name == "run"]
    assert len(_read(run, "user_message")) == 1
    classes = {n.name: n for n in ast.parse((harness / "agent.py").read_text()).body if isinstance(n, ast.ClassDef)}
    methods = {(c, m.name): m for c, node in classes.items() for m in node.body if isinstance(m, ast.FunctionDef)}
    assert len(_read(methods["_RunInProgress", "__init__"], "request")) == 1
    assert len(_read(methods["Agent", "invoke"], "content")) == 2
    source = ast.unparse(methods["Agent", "invoke"])
    assert source.count(".content") == 1  # the one that gives `content`
