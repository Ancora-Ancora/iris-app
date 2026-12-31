import ast
import json
import io
import logging
import pathlib
import sys

import pytest

from iris.gates.approval import ApprovalGate, ask_on_terminal
from iris.harness.gateway import ProviderError
from iris.harness.tool_turn import (
    DENIED,
    MAX_CALLS,
    Outcome,
    TurnResult,
    handle_calls,
    offered,
    run_turn,
)
from iris.mock_backend.store import Store
from iris.schemas.effect import Effect, Shown
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.tools import RiskLevel, ToolSpec
from iris.tools import build_registry, recall, save_note, search_web, send_message, set_reminder
from tests.fakes import FakeProvider
from tests.test_approval import FakeStdin, TtyErr

REMINDER = '{"text": "Call Anna", "due_at": "2026-01-20T10:00:00+01:00"}'
MESSAGE = '{"to": "marta", "text": "Arrivo alle 8"}'
USER = [{"role": "user", "content": "do it"}]


def reply(content="", calls=(), reason=None):
    return LLMResponse(
        content=content,
        tool_calls=list(calls),
        usage=Usage(1, 1),
        finish_reason=reason or ("tool_calls" if calls else "stop"),
    )


def call(n, name, arguments):
    return ToolCall(f"c{n}", name, arguments)


class Ask:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def __call__(self, description):
        self.asked.append(description)
        return self.answers.pop(0) if self.answers else False


def setup(responses, *answers):
    store = Store()
    registry = build_registry(store)
    ask = Ask(*answers)
    provider = FakeProvider(responses=responses)
    return store, registry, ask, provider, ApprovalGate(registry, ask)


def test_no_calls_is_one_request():
    store, registry, ask, provider, gate = setup([reply("hello")])
    result = run_turn(provider, USER, registry, gate)
    assert result == TurnResult("hello", ())
    assert len(provider.calls) == 1


def test_one_reminder_two_requests():
    c = call(1, "set_reminder", REMINDER)
    store, registry, ask, provider, gate = setup([reply("let me", [c]), reply("done")])
    before = len(store.list_reminders())
    messages = list(USER)
    result = run_turn(provider, messages, registry, gate)
    assert result.answer == "done"
    assert len(provider.calls) == 2
    offered = provider.tools_seen[0]
    declared = [m.SPEC for m in (recall, search_web, save_note, set_reminder, send_message)]
    assert offered == [
        {"name": s.name, "description": s.description, "parameters": s.parameters}
        for s in declared
    ]
    assert provider.tools_seen[1] is None
    second = provider.calls[1]
    assert second[:1] == USER
    assert second[1]["role"] == "assistant" and second[1]["content"] == "let me"
    assert second[1]["tool_calls"] == [c]
    assert second[2]["role"] == "tool" and second[2]["tool_call_id"] == "c1"
    assert second[2]["content"] == result.outcomes[0].result.content
    assert len(second) == 3
    assert len(store.list_reminders()) == before + 1
    assert ask.asked == []
    assert messages == USER
    assert result.outcomes[0].status == "done"


def test_raising_tool_goes_to_the_model():
    store, registry, ask, provider, gate = setup([reply("", [call(1, "boom", "{}")]), reply("ok")])

    def boom():
        raise RuntimeError("it broke")

    registry.register(ToolSpec("boom", "Fails.", {"type": "object"}, RiskLevel.READ_ONLY), boom)
    result = run_turn(provider, USER, registry, gate)
    assert provider.calls[1][-1]["content"].startswith("ERROR: ")
    assert result.answer == "ok"
    assert result.outcomes[0].status == "failed"


def test_second_request_encodes_when_a_tool_returns_a_surrogate():
    store, registry, ask, provider, gate = setup([reply("", [call(1, "dirty", "{}")]), reply("ok")])
    spec = ToolSpec("dirty", "Returns bad text.", {"type": "object"}, RiskLevel.READ_ONLY)
    registry.register(spec, lambda: "caf\udcff ok")
    run_turn(provider, USER, registry, gate)
    json.dumps(provider.calls[1], ensure_ascii=False, default=str).encode("utf-8")
    assert provider.calls[1][-1]["content"] == "caf\ufffd ok"


def test_denied_message():
    c = call(1, "send_message", MESSAGE)
    store, registry, ask, provider, gate = setup([reply("", [c]), reply("not sent")], False)
    result = run_turn(provider, USER, registry, gate)
    assert store.list_messages() == []
    assert len(ask.asked) == 1
    assert result.outcomes[0].result.error == DENIED
    assert result.outcomes[0].status == "denied"
    assert provider.calls[1][-1]["content"] == (
        "DENIED: the person did not approve; the action was NOT performed"
    )
    assert result.answer == "not sent"


def test_approved_message_and_two_messages_asked_twice():
    c = call(1, "send_message", MESSAGE)
    store, registry, ask, provider, gate = setup([reply("", [c]), reply("sent")], True)
    run_turn(provider, USER, registry, gate)
    assert len(store.list_messages()) == 1
    c2 = call(2, "send_message", MESSAGE)
    store, registry, ask, provider, gate = setup([reply("", [c, c2]), reply("x")], True, True)
    run_turn(provider, USER, registry, gate)
    assert len(ask.asked) == 2 and len(store.list_messages()) == 2


def test_ambiguous_recipient_is_not_asked():
    store, registry, ask, provider, gate = setup(
        [reply("", [call(1, "send_message", MESSAGE)]), reply("x")], True
    )
    store.add_contact("Marta Bianchi", "email", "mb@example.com")
    result = run_turn(provider, USER, registry, gate)
    assert ask.asked == [] and store.list_messages() == []
    error = result.outcomes[0].result.error
    assert error is not None and "Marta Rossi" in error and "Marta Bianchi" in error
    assert provider.calls[1][-1]["content"] == f"ERROR: {error}"


def test_reminder_then_denied_message():
    calls = [call(1, "set_reminder", REMINDER), call(2, "send_message", MESSAGE)]
    store, registry, ask, provider, gate = setup([reply("", calls), reply("x")], False)
    before = len(store.list_reminders())
    result = run_turn(provider, USER, registry, gate)
    assert len(store.list_reminders()) == before + 1 and store.list_messages() == []
    assert [o.status for o in result.outcomes] == ["done", "denied"]
    assert [o.call.id for o in result.outcomes] == ["c1", "c2"]
    tool_messages = [m for m in provider.calls[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert tool_messages[0]["content"].startswith("{")
    assert tool_messages[1]["content"] == (
        "DENIED: the person did not approve; the action was NOT performed"
    )


def test_nine_reminders():
    calls = [call(n, "set_reminder", REMINDER) for n in range(1, 10)]
    store, registry, ask, provider, gate = setup([reply("", calls), reply("x")])
    before = len(store.list_reminders())
    result = run_turn(provider, USER, registry, gate)
    assert MAX_CALLS == 8
    assert len(store.list_reminders()) == before + 8
    assert result.outcomes[8].result.error == "not handled: at most 8 calls per turn"
    assert len([m for m in provider.calls[1] if m["role"] == "tool"]) == 9


@pytest.mark.parametrize("reason", ["length", "content_filter", "other"])
def test_incomplete_answer_runs_nothing(reason):
    calls = [call(1, "set_reminder", REMINDER), call(2, "send_message", MESSAGE)]
    store, registry, ask, provider, gate = setup([reply("", calls, reason), reply("x")], True)
    before = len(store.list_reminders())
    result = run_turn(provider, USER, registry, gate)
    assert len(store.list_reminders()) == before and store.list_messages() == []
    assert ask.asked == [] and len(provider.calls) == 2
    expected = f"not handled: the request was incomplete (finish reason {reason})"
    assert [o.result.error for o in result.outcomes] == [expected, expected]
    tool_messages = [m for m in provider.calls[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["c1", "c2"]
    assert [m["content"] for m in tool_messages] == [f"ERROR: {expected}"] * 2


def test_second_answer_with_calls_runs_nothing():
    c = call(1, "set_reminder", REMINDER)
    store, registry, ask, provider, gate = setup([reply("", [c]), reply("final", [c])])
    before = len(store.list_reminders())
    result = run_turn(provider, USER, registry, gate)
    assert result.answer == "final" and len(provider.calls) == 2
    assert len(store.list_reminders()) == before + 1


@pytest.mark.parametrize("blank", ["", "\u200d"])
def test_blank_second_answer(blank):
    calls = [call(1, "set_reminder", REMINDER), call(2, "send_message", MESSAGE)]
    store, registry, ask, provider, gate = setup([reply("", calls), reply(blank)], False)
    result = run_turn(provider, USER, registry, gate)
    assert "send_message: denied" in result.answer
    assert "set_reminder: done" in result.answer
    assert len(result.answer.splitlines()) >= 2


def test_interrupted_second_question():
    calls = [call(1, "send_message", MESSAGE), call(2, "send_message", MESSAGE)]
    store, registry, ask, provider, gate = setup([reply("", calls), reply("x")], True, False)
    result = run_turn(provider, USER, registry, gate)
    assert len(store.list_messages()) == 1
    assert [o.status for o in result.outcomes] == ["done", "denied"]
    assert result.answer == "x"


def test_provider_failure_after_tools_propagates():
    c = call(1, "set_reminder", REMINDER)
    store, registry, ask, provider, gate = setup([reply("", [c]), ProviderError("down")])
    before = len(store.list_reminders())
    with pytest.raises(ProviderError):
        run_turn(provider, USER, registry, gate)
    assert len(store.list_reminders()) == before + 1


def test_log_lines(caplog):
    calls = [call(n, "send_message", MESSAGE) for n in (1, 2)]
    calls.insert(0, call(3, "set_reminder", REMINDER))
    store, registry, ask, provider, gate = setup([reply("", calls), reply("x")], True, False)
    with caplog.at_level(logging.INFO, logger="iris.harness.tool_turn"):
        run_turn(provider, USER, registry, gate)
    messages = [r.getMessage() for r in caplog.records if r.name == "iris.harness.tool_turn"]
    assert messages == [
        "call 1/3: set_reminder done",
        "call 2/3: send_message done",
        "call 3/3: send_message denied",
    ]
    assert not any("Marta" in m or "Arrivo" in m for m in messages)


def test_name_with_control_characters_is_one_line(caplog):
    c = call(1, "bad\nname\x1b[0m", "{}")
    store, registry, ask, provider, gate = setup([reply("", [c]), reply("x")])
    with caplog.at_level(logging.INFO, logger="iris.harness.tool_turn"):
        run_turn(provider, USER, registry, gate)
    messages = [r.getMessage() for r in caplog.records if r.name == "iris.harness.tool_turn"]
    assert len(messages) == 1 and "\n" not in messages[0] and "\x1b" not in messages[0]


def test_only_handle_calls_executes_tools():
    root = pathlib.Path(__file__).resolve().parent.parent / "iris"
    users = set()
    for path in root.rglob("*.py"):
        if path.name in ("database.py", "memory.py", "sqlite_store.py", "state_manager.py", "telemetry.py"):
            continue  # what they execute is SQL
        for func in ast.walk(ast.parse(path.read_text())):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(func):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "execute":
                    users.add((path.relative_to(root).as_posix(), func.name))
    # `_Watched.execute` only delegates, so that each outcome is shown as soon as it is known.
    # The two of `Choices` execute SQL; the rest of kept.py stays watched.
    assert users == {
        ("harness/tool_turn.py", "handle_calls"),
        ("live_conversation.py", "execute"),
        ("kept.py", "mode"),
        ("kept.py", "choose"),
    }


def test_handle_calls_one_outcome_per_call_in_order(caplog):
    first = call(1, "send_message", MESSAGE)
    second = call(2, "set_reminder", REMINDER)
    store, registry, ask, provider, gate = setup([], False)
    with caplog.at_level(logging.INFO, logger="iris.harness.tool_turn"):
        outcomes = handle_calls([first, second], "tool_calls", registry, gate)
    assert [o.call for o in outcomes] == [first, second]
    assert [o.status for o in outcomes] == ["denied", "done"]
    assert [r.getMessage() for r in caplog.records] == [
        "call 1/2: send_message denied",
        "call 2/2: set_reminder done",
    ]


def test_outcome_message_texts():
    from iris.schemas.tools import ToolResult

    c = call(1, "x", "{}")
    assert Outcome(c, ToolResult("c1", "ok")).message == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "ok",
    }
    assert Outcome(c, ToolResult("c1", "", DENIED)).message["content"] == (
        "DENIED: the person did not approve; the action was NOT performed"
    )
    assert Outcome(c, ToolResult("c1", "", "bad")).message["content"] == "ERROR: bad"


def test_outcome_line():
    from iris.schemas.tools import ToolResult

    c = call(1, "send_message", "{}")
    assert Outcome(c, ToolResult("c1", "", DENIED)).line == "send_message: denied"


def test_offered_lists_the_registry_specs():
    store, registry, ask, provider, gate = setup([])
    assert [t["name"] for t in offered(registry)] == [s.name for s in registry.specs()]


def test_outcome_status_values():
    from iris.schemas.tools import ToolResult

    c = call(1, "x", "{}")
    assert Outcome(c, ToolResult("c1", "ok")).status == "done"
    assert Outcome(c, ToolResult("c1", "", DENIED)).status == "denied"
    assert Outcome(c, ToolResult("c1", "", "bad")).status == "failed"


def test_unresolvable_reference_is_an_error_not_a_crash():
    store, registry, ask, provider, gate = setup(
        [reply("", [call(1, "ref", '{"a": 1}')]), reply("ok")]
    )
    schema = {"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}}
    registry.register(ToolSpec("ref", "Refers.", schema, RiskLevel.READ_ONLY), lambda **kw: "x")
    result = run_turn(provider, USER, registry, gate)
    assert result.outcomes[0].result.error == "arguments cannot be checked"
    assert result.outcomes[0].status == "failed"


def test_overflowing_multiple_of_is_an_error_not_a_crash():
    store, registry, ask, provider, gate = setup(
        [reply("", [call(1, "mult", '{"a": 1e999}')]), reply("ok")]
    )
    schema = {"type": "object", "properties": {"a": {"multipleOf": 0.1}}}
    registry.register(ToolSpec("mult", "Multiples.", schema, RiskLevel.READ_ONLY), lambda **kw: "x")
    result = run_turn(provider, USER, registry, gate)
    assert result.outcomes[0].result.error == "arguments cannot be checked"



def test_tool_failing_with_the_text_denied_is_a_failure():
    store, registry, ask, provider, gate = setup([reply("", [call(1, "boom", "{}")]), reply("ok")])

    def boom():
        raise RuntimeError("DENIED")

    registry.register(ToolSpec("boom", "Fails.", {"type": "object"}, RiskLevel.READ_ONLY), boom)
    result = run_turn(provider, USER, registry, gate)
    assert result.outcomes[0].result.error == "the tool failed: DENIED"
    assert result.outcomes[0].status == "failed"
    assert provider.calls[1][-1]["content"] == "ERROR: the tool failed: DENIED"



def test_ninth_call_of_a_truncated_answer_names_the_incomplete_request():
    calls = [call(n, "set_reminder", REMINDER) for n in range(1, 10)]
    store, registry, ask, provider, gate = setup([reply("", calls, "length"), reply("x")])
    result = run_turn(provider, USER, registry, gate)
    expected = "not handled: the request was incomplete (finish reason length)"
    assert {o.result.error for o in result.outcomes} == {expected}


@pytest.mark.parametrize("blank", ["\u200b", "\ufeff", "\u2060", "\x00"])
def test_second_answer_of_refused_characters_gives_the_fallback(blank):
    c = call(1, "set_reminder", REMINDER)
    store, registry, ask, provider, gate = setup([reply("", [c]), reply(blank)])
    result = run_turn(provider, USER, registry, gate)
    assert result.answer.startswith("The model gave no answer text.")
    assert "set_reminder: done" in result.answer


def test_failed_call_is_listed_when_the_second_answer_is_blank():
    c = call(1, "set_reminder", '{"text": "Call Anna", "due_at": "domani"}')
    store, registry, ask, provider, gate = setup([reply("", [c]), reply("")])
    result = run_turn(provider, USER, registry, gate)
    assert "set_reminder: failed" in result.answer


def test_note_is_saved_without_asking():
    c = call(1, "save_note", '{"content": "Buy milk"}')
    store, registry, ask, provider, gate = setup([reply("", [c]), reply("saved")])
    result = run_turn(provider, USER, registry, gate)
    assert store.list_notes()[-1].content == "Buy milk"
    assert ask.asked == [] and result.outcomes[0].status == "done"


def _turn_on_terminal(monkeypatch, stdin, stderr):
    """A Turn asking for a message, with the real question on the given streams."""
    store = Store()
    registry = build_registry(store)
    provider = FakeProvider(
        responses=[reply("", [call(1, "send_message", MESSAGE)]), reply("the answer")]
    )
    with monkeypatch.context() as patched:
        patched.setattr(sys, "stdin", stdin)
        patched.setattr(sys, "stderr", stderr)
        result = run_turn(provider, USER, registry, ApprovalGate(registry, ask_on_terminal))
    return store, result


def test_turn_sends_after_a_yes_on_the_terminal(monkeypatch):
    store, result = _turn_on_terminal(monkeypatch, FakeStdin("s\n"), TtyErr())
    assert len(store.list_messages()) == 1
    assert result.outcomes[0].status == "done"


@pytest.mark.parametrize(
    ("stdin", "stderr", "reads"),
    [
        (FakeStdin("s\n", tty=False), TtyErr(), 0),
        (FakeStdin("s\n"), io.StringIO(), 0),
        (FakeStdin(""), TtyErr(), 1),
        (FakeStdin(error=KeyboardInterrupt()), TtyErr(), 1),
    ],
    ids=["yes from a pipe", "question nobody can see", "input closed", "interrupted"],
)
def test_turn_goes_on_without_sending(monkeypatch, stdin, stderr, reads):
    store, result = _turn_on_terminal(monkeypatch, stdin, stderr)
    assert store.list_messages() == []
    assert result.outcomes[0].status == "denied"
    assert result.answer == "the answer"
    assert stdin.reads == reads
    assert ("approval needs a terminal" in stderr.getvalue()) is (reads == 0)


class Failing:
    """A critical tool that raises where it is told to: at resolve, or at what a yes runs."""

    def __init__(self, exception, where):
        self.exception, self.where = exception, where
        self.resolved = self.runs = 0

    def resolve(self):
        self.resolved += 1
        if self.where == "resolve":
            raise self.exception

        def run():
            self.runs += 1
            raise self.exception

        return Effect(lambda: "ran without a yes", Shown("quit"), run)


def _turn_with_a_failing_tool(exception, where):
    tool = Failing(exception, where)
    store, registry, ask, provider, gate = setup(
        [reply("", [call(1, "quit", "{}")]), reply("the answer")], True
    )
    registry.register(ToolSpec("quit", "Quits.", {"type": "object"}, RiskLevel.CRITICAL), tool)
    return tool, lambda: run_turn(provider, USER, registry, gate)


@pytest.mark.parametrize("exception", [SystemExit, GeneratorExit])
@pytest.mark.parametrize(("where", "approved"), [("resolve", False), ("run", True)])
def test_a_tool_cannot_stop_the_turn(exception, where, approved):
    tool, turn = _turn_with_a_failing_tool(exception(), where)
    result = turn()
    assert result.answer == "the answer"
    assert result.outcomes[0].status == "failed"
    assert result.outcomes[0].result.approved is approved
    assert tool.resolved == 1


@pytest.mark.parametrize("where", ["resolve", "run"])
def test_the_person_can_interrupt_a_tool_at_any_point(where):
    tool, turn = _turn_with_a_failing_tool(KeyboardInterrupt(), where)
    with pytest.raises(KeyboardInterrupt):
        turn()


def test_a_granted_call_says_so_also_when_it_fails_with_the_text_denied():
    tool, turn = _turn_with_a_failing_tool(RuntimeError("DENIED"), "run")
    result = turn().outcomes[0].result
    assert result.error == "the tool failed: DENIED" and result.approved is True


def test_only_a_granted_call_says_it_was_approved():
    calls = [call(1, "send_message", MESSAGE), call(1, "send_message", MESSAGE), call(2, "set_reminder", REMINDER)]
    store, registry, ask, provider, gate = setup([], True, False)
    outcomes = handle_calls(calls, "tool_calls", registry, gate)
    assert [o.result.approved for o in outcomes] == [True, False, False]
    assert [o.status for o in outcomes] == ["done", "denied", "done"]
    assert len(ask.asked) == 2 and len(store.list_messages()) == 1
