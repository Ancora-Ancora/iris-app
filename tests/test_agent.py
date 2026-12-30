"""What the framework adds to the loop; the behaviour of the loop itself is in test_loop.py."""

import threading

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness import agent as module
from iris.harness.agent import build_agent
from iris.harness.budget import RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.schemas.context import ContextPolicy, Message
from iris.schemas.llm import Usage
from iris.schemas.run import StopReason
from iris.schemas.tools import RiskLevel, ToolSpec
from iris.tools.registry import ToolRegistry


def registry(effects, threads=None):
    tools = ToolRegistry()

    def act(x):
        effects.append(x)
        if threads is not None:
            threads.append(threading.current_thread())
        return f"ok {x}"

    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}
    tools.register(ToolSpec("act", "Acts.", schema, RiskLevel.SIDE_EFFECT), act)
    return tools


def built(provider, tools, **more):
    return build_agent(tools, "Sei IRIS.", provider=provider, gate=ApprovalGate(tools, lambda _: False), **more)


def ask(agent, text="ciao"):
    return agent.invoke([Message("user", text)])


def test_effects_follow_the_order_proposed_though_the_framework_starts_them_backwards(monkeypatch):
    started, last_in = [], threading.Event()
    given = module._RunMiddleware.wrap_tool_call

    def backwards(self, request, handler):
        if request.tool_call["id"] == "0":
            assert last_in.wait(5)  # both are in progress together, the second first
        started.append(request.tool_call["id"])
        last_in.set()
        return given(self, request, handler)

    monkeypatch.setattr(module._RunMiddleware, "wrap_tool_call", backwards)
    effects, threads = [], []
    run = ask(built(ScriptedProvider([calls(("act", {"x": 1}), ("act", {"x": 2})), answer("Fatto.")]), registry(effects, threads)))
    assert started == ["1", "0"] and effects == [1, 2]
    assert [r.content for r in run.turns[0].results] == ["ok 1", "ok 2"]
    assert set(threads) == {threading.main_thread()}  # where Ctrl-C arrives, also at the approval question


def test_a_budget_used_up_asks_nothing():
    provider, budget = ScriptedProvider([answer("mai")]), RunBudget(10)
    budget.charge(Usage(10, 0), "m")
    run = ask(built(provider, registry([]), budget=budget, model="m"))
    assert run.stop_reason is StopReason.MAX_COST and run.turns == [] and provider.requests == []


def test_a_budget_used_up_by_the_summary_before_a_request():
    provider, budget = ScriptedProvider([answer("Uno."), answer("mai")]), RunBudget(1000)

    def summary(messages):
        budget.charge(Usage(1000, 0), "m")
        return answer("Riassunto.")

    tools = registry([])
    context = ContextManager("Sei IRIS.", ContextPolicy(compact_threshold=0, keep_recent=0), archive=ContextArchive(), complete=summary)
    loop = AgentLoop(provider, tools, ApprovalGate(tools, lambda _: False), context, budget=budget, model="m")
    context.keep(loop.run("prima"))
    assert loop.run("seconda").stop_reason is StopReason.MAX_COST
    assert len(provider.requests) == 1


def test_history_of_the_conversation_is_in_the_next_run():
    provider = ScriptedProvider([answer("Ciao Marta."), answer("Marta.")])
    agent = built(provider, registry([]))
    ask(agent, "Sono Marta")
    ask(agent, "Chi sono?")
    seen = [m["content"] for m in provider.requests[1][0]]
    assert seen[0] == "Sei IRIS." and seen[2] == "Ciao Marta." and seen[-1].endswith("Chi sono?")


def test_no_tracer_whatever_the_environment_asks(monkeypatch):
    from langsmith import utils

    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "x")
    utils.get_env_var.cache_clear()
    assert utils.tracing_is_enabled()
    seen = []

    class Watching(ScriptedProvider):
        def complete(self, messages, tools=None):
            seen.append(utils.tracing_is_enabled())
            return super().complete(messages, tools)

    handlers = []
    given = module._Bridge._generate
    monkeypatch.setattr(module._Bridge, "_generate", lambda self, messages, stop=None, run_manager=None, **k: (
        handlers.extend(run_manager.handlers), given(self, messages, stop, run_manager, **k))[1])
    try:
        ask(built(Watching([answer("ok")]), registry([])))
    finally:
        monkeypatch.undo()
        utils.get_env_var.cache_clear()
    assert seen == [False] and handlers == []


def test_only_one_module_knows_the_framework():
    from pathlib import Path

    ways = [f"{word} {package}" for word in ("import", "from") for package in ("lang", "deepagents")]
    names = {p.name for p in Path("iris").rglob("*.py") if any(way in p.read_text() for way in ways)}
    assert names == {"agent.py", "deep_agent.py"}


@pytest.mark.parametrize("messages", [[], [Message("assistant", "x")], [Message("user", "a"), Message("user", "b")]])
def test_only_one_message_of_the_person(messages):
    with pytest.raises(ValueError):
        built(ScriptedProvider([answer("x")]), registry([])).invoke(messages)


def test_claude_in_the_loop(monkeypatch):
    from iris.config import load_settings
    from iris.harness.gateway import create_provider
    from tests.test_anthropic_provider import FakeClient, make_response

    client = FakeClient(make_response())
    monkeypatch.setattr("anthropic.Anthropic", lambda **options: client)
    monkeypatch.setenv("IRIS_PROVIDER", "anthropic"), monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    run = ask(built(create_provider(load_settings()), registry([])))
    assert run.stop_reason is StopReason.COMPLETED and run.final_message
    [request] = client.calls
    assert request["system"] == "Sei IRIS." and [t["name"] for t in request["tools"]] == ["act"]


@pytest.mark.parametrize("name", ["LANGCHAIN_TRACING", "LANGCHAIN_HANDLER"])
def test_the_old_variables_of_the_framework_change_nothing(monkeypatch, name):
    monkeypatch.setenv(name, "true")
    assert ask(built(ScriptedProvider([answer("ok")]), registry([]))).final_message == "ok"


def test_the_framework_is_imported_whatever_the_environment():
    import os
    import subprocess
    import sys

    odd = os.environ | {"LANGGRAPH_DEFAULT_RECURSION_LIMIT": "abc"}
    assert subprocess.run([sys.executable, "-c", "import iris.harness.agent"], env=odd, capture_output=True).returncode == 0


def test_memory_does_not_grow_with_the_square_of_the_turns():
    import tracemalloc

    from iris.harness.turn_controller import TurnController

    class Forgetful(ScriptedProvider):
        def complete(self, messages, tools=None):
            self.requests.clear()  # or what grows is the record of this double
            return super().complete(messages, tools)

    def peak(turns):
        agent = built(Forgetful([calls(("act", {"x": 1}))]), registry([]), controller=TurnController(turns))
        tracemalloc.start()
        assert len(ask(agent).turns) == turns
        used = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return used

    peak(5)  # what is loaded once
    assert peak(120) < 8 * peak(30)


def test_calls_without_content():
    from iris.schemas.llm import LLMResponse

    call = calls(("act", {"x": 1})).tool_calls
    provider = ScriptedProvider([LLMResponse(None, call, Usage(1, 1), "tool_calls"), answer("Fatto.")])
    run = ask(built(provider, registry([])))
    assert run.stop_reason is StopReason.COMPLETED and run.turns[0].message is None


def test_both_ways_to_install_give_the_same_packages():
    import tomllib
    from pathlib import Path

    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    asked = [*project["dependencies"], *project["optional-dependencies"]["dev"]]
    assert Path("requirements.txt").read_text().split() == asked


def test_only_the_packages_asked_for_are_imported():
    import ast
    import re
    import sys
    from pathlib import Path

    asked = {re.split(r"[\[<>=]", line)[0].replace("-", "_") for line in Path("requirements.txt").read_text().split()}
    known = asked - {"pillow", "python_docx", "markdown_it_py", "pyyaml"} | {"PIL", "docx", "markdown_it", "yaml", "iris"} | sys.stdlib_module_names
    known |= {"pypdfium2", "pydantic_core", "starlette"}  # brought by pdfplumber, pydantic and fastapi
    imported = set()
    for file in Path("iris").rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = [one.name for one in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and not node.level else []
            imported |= {(name.split(".")[0], str(file)) for name in names}
    assert {(name, file) for name, file in imported if name not in known} == set()


def test_what_the_agent_imports_of_the_framework_is_pinned():
    import re
    from pathlib import Path

    imported = {m[1].replace("_", "-") for m in re.finditer(r"^from (lang\w+)", Path(module.__file__).read_text(), re.M)}
    pinned = {line.split("==")[0] for line in Path("requirements.txt").read_text().split() if "==" in line}
    assert imported <= pinned
