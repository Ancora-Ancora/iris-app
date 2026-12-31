"""A Conversation saved and taken up again, against the same one never interrupted."""

from dataclasses import replace
from datetime import datetime

import pytest

from iris.harness.compaction import references_in, summary_message
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.exchange import Exchange, exchanges_as_text, read_exchanges
from iris.harness.database import Database
from iris.harness.state_manager import Checkpoint, StateManager
from iris.schemas.context import ContextPolicy, Message
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.memory import SessionState
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import RiskLevel, ToolResult

AT = datetime.fromisoformat("2026-12-18T10:00:00+01:00")
RISKS = {"note": RiskLevel.SIDE_EFFECT, "send": RiskLevel.CRITICAL, "read": RiskLevel.READ_ONLY}
LONG = "\n".join(f"line {i} blah blah blah" for i in range(200))
WIDE = ContextPolicy(max_tool_result_tokens=500)


def turn(*calls, index=1):
    ids = [f"{index}-{i}" for i in range(len(calls))]
    return Turn(
        index,
        [ToolCall(i, name, "{}") for i, (name, _, _) in zip(ids, calls)],
        [ToolResult(i, content, error) for i, (_, content, error) in zip(ids, calls)],
        None,
    )


def finished(n, *turns, text=None):
    return AgentRun(f"r{n}", list(turns), text or f"answer {n}", StopReason.COMPLETED, Usage(0, 0), AT, AT)


OPEN = AgentRun("open", [], None, None, Usage(0, 0), AT, None)
RUNS = [
    (finished(1, turn(("read", LONG, None), ("note", '{"id": "n1"}', None))), False),
    (finished(2, turn(("send", "sent", None)), turn(("send", "", "DENIED"), index=2)), False),
    (finished(3, turn(("note", "", "blank"))), True),
]


def summaries(messages):
    return LLMResponse("They talked.", [], Usage(10, 5), "stop")


def manager(policy=WIDE, archive=None):
    archive = archive if archive is not None else ContextArchive(500)
    return ContextManager("ID", policy, archive, complete=summaries, risk=RISKS.get), archive


def keep(context, runs):
    for run, protected in runs:
        context.start(f"request {run.run_id}", at=AT)
        context.build(replace(run, turns=[], final_message=None, stop_reason=None))
        context.build(replace(run, final_message=None, stop_reason=None))
        context.keep(run, protected=protected)


def reopened(context, archive, policy=WIDE, runs=()):
    """The Conversation as another program finds it in the file."""
    db = Database()
    StateManager(db).write(Checkpoint(SessionState("s", context.conversation()), archive, "s"))
    found = StateManager(db).read("s", 500)
    again, _ = manager(policy, found.archive)
    again.resume(found.state.messages, runs)
    return again, found.archive


def ask(context, text="new"):
    context.start(text, at=AT)
    return context.build(OPEN)


def test_next_request_is_the_one_of_the_conversation_never_interrupted():
    context, archive = manager()
    keep(context, RUNS)
    again, restored = reopened(context, archive)
    assert ask(again) == ask(context)
    assert restored.read("arc-1") == archive.read("arc-1")


def test_goes_on_as_the_same_conversation():
    context, archive = manager()
    keep(context, RUNS[:1])
    again, _ = reopened(context, archive)
    keep(context, RUNS[1:])
    keep(again, RUNS[1:])
    twice, _ = reopened(again, again._archive)
    assert ask(twice) == ask(again) == ask(context)


@pytest.mark.parametrize("policy", [
    ContextPolicy(max_tokens=1200, compact_threshold=0.5, keep_recent=2, max_tool_result_tokens=500),
    ContextPolicy(max_tokens=700, compact_threshold=1, max_tool_result_tokens=500),
])  # fmt: skip
def test_reduced_then_saved_goes_on_the_same(policy):
    context, archive = manager(policy)
    keep(context, RUNS)
    keep(context, [(finished(n, text="blah " * 60), False) for n in range(4, 8)])
    assert context.measures.compactions + context.measures.restarts > 0
    again, _ = reopened(context, archive, policy)
    assert again.conversation() == context.conversation()
    first, second = ask(context), ask(again)
    assert first == second


def test_a_smaller_budget_applies():
    context, archive = manager()
    keep(context, RUNS)
    keep(context, [(finished(n, text="blah " * 60), False) for n in range(4, 12)])
    small = ContextPolicy(max_tokens=700, compact_threshold=0.5, keep_recent=2, max_tool_result_tokens=500)
    again, restored = reopened(context, archive, small)
    ask(again)
    measures = again.measures
    assert measures.compactions + measures.restarts > 0 and measures.requests[-1].tokens <= 700


def test_new_summary_names_the_old_references():
    policy = ContextPolicy(max_tokens=100_000, compact_threshold=0, keep_recent=0, max_tool_result_tokens=500)
    context, archive = manager(policy)
    keep(context, [RUNS[0], (finished(4, text="blah " * 60), False)])
    old = [ref for m in context.conversation() for ref in references_in(m)]
    again, restored = reopened(context, archive, policy)
    keep(again, [(finished(5, text="blah " * 90), False)])
    messages = ask(again)
    new = [ref for m in messages for ref in references_in(m)]
    assert old and set(old) < set(new) and all(restored.read(ref) for ref in new)


def test_restart_after_a_resume_tells_what_was_done():
    context, archive = manager()
    keep(context, RUNS)
    runs = [run for run, _ in RUNS]
    again, _ = reopened(context, archive, runs=runs)
    context.start("goal", at=AT), again.start("goal", at=AT)
    expected, handoffs = context.restart("goal", OPEN), again.restart("goal", OPEN)
    assert expected == handoffs and "- send({}): denied" in handoffs[1].content
    again.keep(finished(9)), context.keep(finished(9))
    third, _ = reopened(again, again._archive, runs=[*runs, finished(9)])
    third.start("goal", at=AT), context.start("goal", at=AT)
    assert third.restart("goal", OPEN)[1] == context.restart("goal", OPEN)[1]


def test_a_message_of_the_person_is_never_a_summary():
    context, archive = manager()
    context.start(summary_message("x", ["arc-1"]).content, at=AT)
    context.keep(finished(1))
    assert not any(references_in(m) for m in context.conversation())


def test_resume_only_at_the_start():
    context, _ = manager()
    context.start("a", at=AT)
    with pytest.raises(RuntimeError):
        context.resume([Message("user", "x")], [])


def test_a_new_conversation_has_nothing_of_a_saved_one():
    context, archive = manager()
    keep(context, RUNS)
    db = Database()
    StateManager(db).write(Checkpoint(SessionState("s", context.conversation()), archive, "s"))
    new, empty = manager()
    assert [m.role for m in ask(new)] == ["system", "user"]
    with pytest.raises(KeyError):
        empty.read("arc-1")


def test_restart_tells_also_the_actions_summarised_and_repeated():
    policy = ContextPolicy(max_tokens=100_000, compact_threshold=0, keep_recent=0, max_tool_result_tokens=500)
    context, archive = manager(policy)
    send = turn(("send", "sent", None))
    runs = [RUNS[0][0], finished(2, send), finished(3, send), finished(4, text="blah " * 90)]
    keep(context, [(run, False) for run in runs])
    again, _ = reopened(context, archive, policy, runs)
    context.start("goal", at=AT), again.start("goal", at=AT)
    expected, handoff = context.restart("goal", OPEN)[1].content, again.restart("goal", OPEN)[1].content
    assert handoff == expected
    assert handoff.count("- send({}): done") == 2 and "- arc-1: result of read" in handoff
    assert "- note({}): done" in handoff


def test_an_approved_replacement_stays_protected_in_another_program():
    handled = turn(("note", LONG, None))
    handled = replace(handled, results=[replace(handled.results[0], approved=True)])
    context, archive = manager()
    keep(context, [(finished(1, handled), False)])
    record = exchanges_as_text((Exchange("request r1", turns=(handled,), run=finished(1, handled)),))
    runs = [e.run for e in read_exchanges(record)]
    assert runs[0].turns[0].results[0].approved is True
    policy = ContextPolicy(max_tokens=100_000, compact_threshold=0, keep_recent=0, max_tool_result_tokens=500)
    again, _ = reopened(context, archive, policy, runs)
    keep(again, [(finished(2, text="blah " * 60), False)])
    messages = ask(again)
    assert again.measures.compactions == 1
    call = next(m for m in messages if m.tool_calls)
    assert call.tool_calls == handled.proposed_calls
    assert messages[messages.index(call) + 1].content == LONG
