import logging
from datetime import datetime

import pytest

from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import MAX_EXTRA, ContextManager
from iris.harness.tokens import message_tokens, tools_tokens
from iris.schemas.context import ContextBudgetExceeded, ContextPolicy, Message
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, Turn
from iris.schemas.tools import ToolResult

AT = datetime.fromisoformat("2026-12-18T10:00:00+01:00")
USER = "Current date and time: Friday 2026-12-18T10:00:00+01:00\n\nhello"
TOOLS = [{"type": "function", "function": {"name": "a", "parameters": {}}}]


def call(i: str, name: str = "t") -> ToolCall:
    return ToolCall(i, name, "{}")


def run(turns: list[Turn]) -> AgentRun:
    return AgentRun("r1", turns, None, None, Usage(0, 0), AT, None)


def two_turns() -> list[Turn]:
    return [
        Turn(1, [call("c1"), call("c2")], [ToolResult("c1", "ok", None), ToolResult("c2", "", "DENIED")], "thinking"),
        Turn(2, [call("c3")], [ToolResult("c3", "", "boom")], None),
    ]


def manager(policy: ContextPolicy = ContextPolicy(), **kw) -> ContextManager:
    m = ContextManager("ID", policy, **kw)
    m.start("hello", at=AT)
    return m


def test_roles_and_contents():
    msgs = manager().build(run(two_turns()))
    assert [m.role for m in msgs] == ["system", "user", "assistant", "tool", "tool", "assistant", "tool"]
    assert msgs[1].content == USER
    assert msgs[2].content == "thinking" and msgs[2].tool_calls == [call("c1"), call("c2")]
    assert [m.tool_call_id for m in msgs[3:5]] == ["c1", "c2"]
    assert msgs[3].content == "ok"
    assert msgs[4].content.startswith("DENIED")
    assert msgs[5].content == "" and msgs[6].content == "ERROR: boom"


def test_matches_what_the_loop_sends():
    from iris.harness.tool_turn import Outcome

    turns = two_turns()
    msgs = manager().build(run(turns))
    expected = [o.message for t in turns for o in (Outcome(c, r) for c, r in zip(t.proposed_calls, t.results))]
    assert [{"role": m.role, "tool_call_id": m.tool_call_id, "content": m.content} for m in msgs if m.role == "tool"] == expected


def test_build_is_repeatable():
    m = manager()
    r = run(two_turns())
    assert m.build(r) == m.build(r)


def test_identity_pinned_and_always_include():
    m = manager(ContextPolicy(always_include=("A", "B")))
    msgs = m.build(run([]))
    assert msgs[0] == Message("system", "ID", pinned=True)
    assert msgs[1:3] == [Message("system", "A", pinned=True), Message("system", "B", pinned=True)]
    assert msgs[3] == Message("user", USER)


def test_extra_items_before_the_user_message():
    m = manager()
    extra = [Message("user", f"e{i}") for i in range(7)]
    msgs = m.build(run([]), extra)
    assert [x.content for x in msgs] == ["ID", *(f"e{i}" for i in range(MAX_EXTRA)), USER]


def test_extra_dropped_from_the_last_over_budget():
    base = manager().build(run([]))
    extra = [Message("user", "x" * 30) for _ in range(3)]
    size = sum(message_tokens(x) for x in base) + message_tokens(extra[0])
    m = manager(ContextPolicy(max_tokens=size))
    assert [x.content for x in m.build(run([]), extra)][1:-1] == [extra[0].content]


def test_extra_other_role_rejected():
    with pytest.raises(ValueError):
        manager().build(run([]), [Message("system", "no")])


def test_budget_exact_and_one_less():
    size = sum(message_tokens(x) for x in manager().build(run([])))
    manager(ContextPolicy(max_tokens=size)).build(run([]))
    with pytest.raises(ContextBudgetExceeded) as err:
        manager(ContextPolicy(max_tokens=size - 1)).build(run([]))
    assert (err.value.needed, err.value.budget) == (size, size - 1)


def test_tools_count_and_failed_build_adds_no_measure():
    size = sum(message_tokens(x) for x in manager().build(run([])))
    m = manager(ContextPolicy(max_tokens=size))
    m.build(run([]))
    m.offer(TOOLS)
    with pytest.raises(ContextBudgetExceeded) as err:
        m.build(run([]))
    assert err.value.needed == size + tools_tokens(TOOLS)
    assert len(m.measures.requests) == 1


def test_measures_reuse():
    m = manager()
    m.offer(TOOLS)
    turns = two_turns()
    sizes = []
    for n in range(3):
        msgs = m.build(run(turns[: n]) if n < 2 else run(turns))
        sizes.append(tools_tokens(TOOLS) + sum(message_tokens(x) for x in msgs))
    got = m.measures
    assert [r.tokens for r in got.requests] == sizes
    assert [r.reused for r in got.requests] == [0, sizes[0], sizes[1]]
    assert got.peak == max(sizes) and got.total == sum(sizes)


def test_tools_change_resets_reuse_and_unchanged_run_reuses_all():
    m = manager()
    m.offer(TOOLS)
    m.build(run([]))
    m.offer(None)
    m.build(run([]))
    m.build(run([]))
    r = m.measures.requests
    assert r[1].reused == 0
    assert r[2].reused == r[2].tokens


def test_start_resets():
    m = manager()
    m.build(run([]))
    m.start("hello", at=AT)
    m.build(run([]))
    assert [r.reused for r in m.measures.requests] == [0]


def test_build_before_start():
    with pytest.raises(RuntimeError):
        ContextManager("ID").build(run([]))


def test_log_line(caplog):
    m = manager()
    with caplog.at_level(logging.INFO, logger="iris.harness.context_manager"):
        m.build(run([]))
        m.build(run([]))
    t = m.measures.requests[0].tokens
    assert [r.getMessage() for r in caplog.records] == [
        f"context 1: about {t} tokens, 0 reused",
        f"context 2: about {t} tokens, {t} reused",
    ]


def test_keeps_given_archive():
    archive = ContextArchive()
    assert ContextManager("ID", archive=archive)._archive is archive
