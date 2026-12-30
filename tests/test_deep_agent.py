"""The complete harness under the loop: what it adds stays away from the model, and the Run is the same."""

import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness import deep_agent as module
from iris.harness.context_manager import ContextManager
from iris.harness.deep_agent import build_deep_agent
from iris.harness.loop import AgentLoop
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.runtime import verification
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import StopReason
from tests import test_agent
from tests.test_agent import ask, registry


def built(provider, tools, **more):
    return build_deep_agent([], tools, "Sei IRIS.", [], provider=provider, gate=ApprovalGate(tools, lambda _: False), **more)


def loop_of(provider, tools, policy=ContextPolicy(), **more):
    return AgentLoop(provider, tools, ApprovalGate(tools, lambda _: False), ContextManager("Sei IRIS.", policy), **more)


def test_only_our_tools_are_offered():
    provider, tools = ScriptedProvider([calls(("act", {"x": 1})), answer("Fatto.")]), registry([])
    ask(built(provider, tools))
    ours = [spec.name for spec in tools.specs()]
    assert [[tool["name"] for tool in offered] for _, offered in provider.requests] == [ours, ours]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("ls", {"path": "{folder}"}),
        ("read_file", {"file_path": "{folder}/a.txt"}),
        ("write_file", {"file_path": "{folder}/a.txt", "content": "x"}),
        ("edit_file", {"file_path": "{folder}/a.txt", "old_string": "x", "new_string": "y"}),
        ("delete", {"file_path": "{folder}/a.txt"}),
        ("glob", {"pattern": "*", "path": "{folder}"}),
        ("grep", {"pattern": "x", "path": "{folder}"}),
        ("execute", {"command": "touch {folder}/a.txt"}),
        ("task", {"description": "Scrivi {folder}/a.txt", "subagent_type": "general-purpose"}),
        ("write_todos", {"todos": [{"content": "Scrivi", "status": "pending"}]}),
    ],
)
def test_a_tool_of_the_framework_is_unknown(tmp_path, name, arguments):
    given = {key: value.format(folder=tmp_path) if isinstance(value, str) else value for key, value in arguments.items()}
    provider = ScriptedProvider([calls((name, given)), answer("Non posso.")])
    run = ask(built(provider, registry([])))
    [result] = run.turns[0].results
    assert f"unknown tool {name}" in result.error
    assert f"unknown tool {name}" in provider.requests[1][0][-1]["content"]  # the model is told
    assert list(tmp_path.iterdir()) == []
    assert run.stop_reason is StopReason.COMPLETED and run.final_message == "Non posso."


def test_the_same_messages_on_both():
    steps = [calls(("act", {"x": 1})), answer("Fatto.")]

    def requests(build):
        provider, clock = ScriptedProvider(steps), FakeClock(datetime(2026, 12, 30, tzinfo=timezone.utc))
        run = ask(build(provider, registry([]), context=ContextManager("Sei IRIS."), controller=TurnController(clock=clock)))
        assert run.stop_reason is StopReason.COMPLETED
        return provider.requests

    complete = requests(built)
    assert len(complete) == 2 and complete == requests(test_agent.built)


@pytest.mark.parametrize(("skills", "mcp", "named"), [(["x"], [], "skills"), ([], ["x"], "external servers")])
def test_what_is_not_supported_yet(skills, mcp, named):
    provider, tools = ScriptedProvider([answer("mai")]), registry([])
    with pytest.raises(ValueError, match=named):
        ask(build_deep_agent(skills, tools, "Sei IRIS.", mcp, provider=provider, gate=ApprovalGate(tools, lambda _: False)))
    assert provider.requests == []


def test_claude_in_the_loop(monkeypatch):
    def in_the_loop(provider, tools):
        loop = loop_of(provider, tools)
        return SimpleNamespace(invoke=lambda messages: loop.run(messages[0].content))

    monkeypatch.setattr(test_agent, "built", in_the_loop)
    test_agent.test_claude_in_the_loop(monkeypatch)


def test_a_very_long_request_reaches_the_model_whole():
    provider, text = ScriptedProvider([answer("Letto.")]), "parola " * 42_858
    assert len(text) > 300_000
    run = loop_of(provider, registry([]), ContextPolicy(max_tokens=1_000_000)).run(text)
    [(messages, _)] = provider.requests
    assert messages[-1]["content"].endswith(text) and run.stop_reason is StopReason.COMPLETED


def test_the_framework_asks_for_no_summary():
    call = calls(("act", {"x": 1})).tool_calls
    steps = [LLMResponse("x" * 1_000_000, call, Usage(1, 1), "tool_calls")] * 4
    provider = ScriptedProvider([*steps, answer("Fatto.")])
    run = loop_of(provider, registry([]), ContextPolicy(max_tokens=10_000_000, compact_threshold=1)).run("ciao")
    assert run.stop_reason is StopReason.COMPLETED
    assert len(provider.requests) == len(run.turns) == 5


@pytest.mark.parametrize("turns", [1, 100])
def test_our_limit_ends_a_long_run(turns):
    provider = ScriptedProvider([calls(("act", {"x": 1}))])
    run = loop_of(provider, registry([]), controller=TurnController(turns)).run("ciao")
    assert run.stop_reason is StopReason.MAX_TURNS and len(provider.requests) == turns


def test_memory_does_not_grow_with_the_square_of_the_turns(monkeypatch):
    monkeypatch.setattr(test_agent, "built", built)
    test_agent.test_memory_does_not_grow_with_the_square_of_the_turns()


def test_effects_in_the_order_proposed(monkeypatch):
    monkeypatch.setattr(test_agent, "built", built)
    test_agent.test_effects_follow_the_order_proposed_though_the_framework_starts_them_backwards(monkeypatch)


def test_nothing_is_traced(monkeypatch):
    monkeypatch.setattr(test_agent, "built", built)
    test_agent.test_no_tracer_whatever_the_environment_asks(monkeypatch)


def test_the_loop_is_on_the_complete_harness(monkeypatch):
    made, given = [], module.create_deep_agent
    monkeypatch.setattr(module, "create_deep_agent", lambda *a, **k: (made.append("deep"), given(*a, **k))[1])
    monkeypatch.setattr("iris.harness.agent.create_agent", lambda *a, **k: pytest.fail("the minimal harness"))
    assert loop_of(ScriptedProvider([answer("ok")]), registry([])).run("ciao").final_message == "ok"
    assert made == ["deep"]


@pytest.mark.parametrize(
    ("options", "unused"),
    [
        (["--minimal"], "iris.harness.deep_agent.create_deep_agent"),
        ([], "iris.harness.agent.create_agent"),
    ],
)
def test_the_option_changes_the_harness(monkeypatch, capsys, options, unused):
    made = []

    def other(*args, **kwargs):
        made.append(unused)
        raise AssertionError("the other harness")

    monkeypatch.setattr(unused, other)
    assert verification.main(options) == 0 and made == []


def loaded_by(program, *packages):
    """Which of the packages a program of its own has imported at its end."""
    report = f"\nimport sys; print(*[p for p in {packages!r} if p in sys.modules])"
    done = subprocess.run([sys.executable, "-c", program + report], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_a_run_does_not_import_the_components_of_others():
    program = """
from iris.gates.approval import ApprovalGate
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer
from iris.tools.registry import ToolRegistry
tools = ToolRegistry()
run = AgentLoop(ScriptedProvider([answer("ok")]), tools, ApprovalGate(tools), ContextManager("I")).run("ciao")
assert run.final_message == "ok"
"""
    others = ("langchain_anthropic", "langchain_google_genai", "anthropic", "openai")
    assert loaded_by(program, "deepagents", *others) == ["deepagents"]


def test_the_framework_is_imported_only_when_needed():
    assert loaded_by("import iris.harness.loop", "langchain", "deepagents") == []


def test_the_exact_version_of_the_framework_is_pinned():
    # The harness leans on what deepagents does not promise from a version to the next.
    lines = (Path(__file__).parents[1] / "requirements.txt").read_text().split()
    assert f"deepagents=={version('deepagents')}" in lines
