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
from iris.harness.agent import build_agent
from iris.harness.context_manager import ContextManager
from iris.harness.deep_agent import build_deep_agent
from iris.harness.loop import AgentLoop
from iris.mock_backend.store import Store
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.runtime import verification
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import StopReason
from iris.skills import Skill, with_skills
from iris.tools import build_registry, load_skill
from iris.workspace.workspace import Workspace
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


def test_an_external_server_is_not_supported_yet():
    provider, tools = ScriptedProvider([answer("mai")]), registry([])
    before = tools.specs()
    with pytest.raises(ValueError, match="external servers"):
        build_deep_agent([SKILL], tools, "Sei IRIS.", ["x"], provider=provider, gate=ApprovalGate(tools, lambda _: False))
    assert provider.requests == [] and tools.specs() == before


SKILL = Skill("verbale", "Scrive il verbale di una riunione.", "Passo uno: elenca le decisioni.", {})


def loading():
    return ScriptedProvider([calls((load_skill.NAME, {"name": SKILL.name})), answer("Fatto.")])


def with_a_skill(provider, tools, **more):
    return build_deep_agent([SKILL], tools, "Sei IRIS.", [], provider=provider, gate=ApprovalGate(tools, lambda _: False), **more)


def test_an_agent_with_a_skill_names_it_and_loads_it():
    provider = loading()
    run = ask(with_a_skill(provider, registry([])))
    first, second = (messages for messages, _ in provider.requests)
    system = first[0]["content"]
    assert system.startswith("Sei IRIS.")
    assert f"- {SKILL.name}: {SKILL.description}" in system
    assert SKILL.instructions not in str(first)
    assert second[-1]["content"] == SKILL.instructions
    assert run.stop_reason is StopReason.COMPLETED


def test_a_skill_is_loaded_with_the_same_messages_on_both():
    def minimal(provider, tools, **more):
        tools.register(load_skill.SPEC, load_skill.make([SKILL]))
        prompt = with_skills("Sei IRIS.", [SKILL])
        return build_agent(tools, prompt, provider=provider, gate=ApprovalGate(tools, lambda _: False), **more)

    steps = [calls((load_skill.NAME, {"name": SKILL.name})), answer("Fatto.")]  # one id for both

    def requests(build):
        provider, clock = ScriptedProvider(steps), FakeClock(datetime(2026, 12, 30, tzinfo=timezone.utc))
        ask(build(provider, registry([]), controller=TurnController(clock=clock)))
        return provider.requests

    complete = requests(with_a_skill)
    assert len(complete) == 2 and complete == requests(minimal)


def test_skills_are_refused_with_a_context_already_made():
    provider, tools = ScriptedProvider([answer("mai")]), registry([])
    before = tools.specs()
    with pytest.raises(ValueError, match="context"):
        with_a_skill(provider, tools, context=ContextManager("Sei IRIS."))
    assert provider.requests == [] and tools.specs() == before


def test_a_second_agent_on_the_same_registry_is_refused():
    tools = registry([])
    with_a_skill(loading(), tools)
    with pytest.raises(ValueError, match="name already taken"):
        with_a_skill(loading(), tools)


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


@pytest.mark.parametrize("build", [build_deep_agent, build_agent], ids=["complete", "minimal"])
def test_the_tools_named_as_those_of_the_framework_are_ours(tmp_path, build):
    workspace = Workspace.for_user("a", root=tmp_path)
    workspace.create("appunti.md", b"vecchio\n")
    tools = build_registry(Store(), workspace=workspace)
    asked = []
    gate = ApprovalGate(tools, lambda question: asked.append(question) or True)
    steps = [
        calls(("write_file", {"path": "appunti.md", "content": "nuovo\n"})),
        calls(("write_todos", {"todos": [{"text": "Scrivi", "status": "DONE"}]})),
        answer("Fatto."),
    ]
    provider = ScriptedProvider(steps)
    more = {"provider": provider, "gate": gate}
    agent = (
        build([], tools, "Sei IRIS.", [], **more) if build is build_deep_agent else build(tools, "Sei IRIS.", **more)
    )

    run = ask(agent)

    names = [tool["name"] for tool in provider.requests[0][1]]
    assert names.count("write_file") == 1 and names.count("write_todos") == 1 and "task" not in names
    assert [turn.results[0].error for turn in run.turns[:2]] == [None, None]
    assert len(asked) == 1 and asked[0].startswith("write_file replaces appunti.md ")
    assert (workspace.folder / "appunti.md").read_text("utf-8") == "nuovo\n"
    assert "Scrivi (fatto)" in (workspace.folder / "plan.md").read_text("utf-8")
