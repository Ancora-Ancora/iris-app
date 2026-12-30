import logging
from datetime import datetime

import pytest

from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import MAX_EXTRA, ContextManager
from iris.harness.tokens import estimate, message_tokens, tools_tokens
from iris.mock_backend.store import Store
from iris.modes import Mode
from iris.schemas.context import ContextBudgetExceeded, ContextMeasures, ContextPolicy, Message
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import RiskLevel, ToolResult
from iris.tools import build_registry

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
    assert msgs[3] == Message("user", USER, pinned=True)


def test_prefix_is_identical_in_consecutive_requests():
    m = manager(ContextPolicy(always_include=("A", "B")))
    first = m.build(run([]))
    second = m.build(run(two_turns()))
    assert [x.content for x in first[:3]] == ["ID", "A", "B"]
    assert second[:3] == first[:3]


def test_extra_items_before_the_user_message():
    m = manager()
    extra = [Message("user", f"e{i}") for i in range(7)]
    msgs = m.build(run([]), extra)
    assert [x.content for x in msgs] == ["ID", *(f"e{i}" for i in range(MAX_EXTRA)), USER]


def test_extra_dropped_from_the_last_over_budget():
    base = manager().build(run([]))
    extra = [Message("user", letter * 30) for letter in "xyz"]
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


def test_other_tools_reset_reuse():
    m = manager()
    m.offer(TOOLS)
    m.build(run([]))
    m.offer([{"type": "function", "function": {"name": "b", "parameters": {}}}])
    m.build(run([]))
    assert m.measures.requests[1].reused == 0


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


def test_archive_cap_above_the_threshold_is_refused():
    with pytest.raises(ValueError, match=r"2000.*500"):
        ContextManager("ID", ContextPolicy(max_tool_result_tokens=500), ContextArchive(2000))


@pytest.mark.parametrize("cap", [500, 499, 100])
def test_archive_cap_equal_or_lower_is_accepted(cap):
    archive = ContextArchive(cap)
    assert archive.max_read_tokens == cap
    assert ContextManager("ID", ContextPolicy(max_tool_result_tokens=500), archive)._archive is archive


def test_no_archive_given_builds_a_matching_one():
    m = ContextManager("ID", ContextPolicy(max_tool_result_tokens=700))
    assert m._archive.max_read_tokens == 700


# --- oversized results ---

POLICY = ContextPolicy(max_tool_result_tokens=500)


def text_of(tokens: int) -> str:
    return "x" * (3 * tokens)


def one_result(content: str, cid: str = "c1", error: str | None = None, run_id: str = "r1") -> AgentRun:
    turn = Turn(1, [call(cid)], [ToolResult(cid, content, error)], None)
    return AgentRun(run_id, [turn], None, None, Usage(0, 0), AT, None)


def tool_message(msgs: list[Message]) -> Message:
    return [m for m in msgs if m.role == "tool"][0]


def test_threshold_is_strict():
    m = manager(POLICY)
    assert tool_message(m.build(one_result(text_of(500)))).content == text_of(500)
    assert tool_message(m.build(one_result(text_of(501)))).content.startswith("[archived result arc-1")


def test_oversized_error_and_denial_stay_whole():
    m = manager(POLICY)
    big = text_of(900)
    assert tool_message(m.build(one_result("", error=big))).content == f"ERROR: {big}"
    assert tool_message(m.build(one_result("", error="DENIED"))).content.startswith("DENIED")
    assert m._archive._entries == {}


def test_excerpt_text_and_follow_on_read():
    lines = [f"line {i:03d} " + "y" * 40 for i in range(100)]
    content = "\n".join(lines)
    archive = ContextArchive(500)
    m = manager(POLICY, archive=archive)
    r = one_result(content)
    out = tool_message(m.build(r)).content
    head, *shown = out.split("\n")
    n, t, split = archive.size("arc-1")
    k = len(shown)
    assert not split and 1 <= k < n
    assert head == (
        f'[archived result arc-1: {n} lines, about {t} tokens; the first {k} lines follow. '
        f'Read on with read_archive(ref="arc-1", offset={k})]'
    )
    assert t == -(-len(content) // 3)
    assert shown == lines[:k]
    assert estimate("\n".join(shown)) <= 200 < estimate("\n".join(lines[: k + 1]))
    assert archive.read("arc-1", k, 5) == "\n".join(lines[k : k + 5])
    assert content not in out
    assert r.turns[0].results[0].content == content


def test_excerpt_split_notice_and_one_line_minimum():
    content = "\U0001f600" * 600
    m = manager(POLICY)
    out = tool_message(m.build(one_result(content))).content.split("\n")
    assert out[1] == "[Lines longer than 200 characters were split.]"
    assert out[2] == "\U0001f600" * 200 and len(out) == 3
    assert "the first 1 lines follow" in out[0] and 'offset=1)]' in out[0]


def test_excerpt_split_notice_with_several_lines():
    content = ("b" * 250 + "\n") * 40
    out = tool_message(manager(POLICY).build(one_result(content))).content.split("\n")
    assert out[1] == "[Lines longer than 200 characters were split.]"
    k = len(out) - 2
    assert f"the first {k} lines follow" in out[0]


def test_five_builds_one_save_and_prefix_counts_excerpt():
    class Counting(ContextArchive):
        saves = 0

        def save(self, content, kind):
            Counting.saves += 1
            return super().save(content, kind)

    m = manager(POLICY, archive=Counting(500))
    content = "\n".join(f"row {i}" + "z" * 30 for i in range(80))
    turns = [Turn(1, [call("c1")], [ToolResult("c1", content, None)], None)]
    for n in range(5):
        if n:
            turns.append(Turn(n + 1, [call(f"d{n}")], [ToolResult(f"d{n}", "small", None)], None))
        msgs = m.build(run(turns))
        assert tool_message(msgs).content.startswith("[archived result arc-1")
    assert Counting.saves == 1
    reqs = m.measures.requests
    excerpt = tool_message(msgs)
    assert reqs[1].reused == reqs[0].tokens
    assert reqs[0].tokens < estimate(content)
    assert message_tokens(excerpt) < reqs[0].tokens


def test_two_oversized_results_in_one_turn_same_call_id():
    turn = Turn(1, [call("c1"), call("c1")], [ToolResult("c1", text_of(600), None), ToolResult("c1", text_of(700), None)], None)
    msgs = manager(POLICY).build(run([turn]))
    tools = [m for m in msgs if m.role == "tool"]
    assert tools[0].content.startswith("[archived result arc-1")
    assert tools[1].content.startswith("[archived result arc-2")


class FailingArchive(ContextArchive):
    def save(self, content, kind):
        raise OSError("disk says " + content[:5])


def test_failing_save_keeps_whole_warns_and_retries(caplog):
    m = manager(POLICY, archive=FailingArchive(500))
    big = text_of(600)
    with caplog.at_level(logging.WARNING, logger="iris.harness.context_manager"):
        assert tool_message(m.build(one_result(big))).content == big
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "xxxxx" not in warnings[0].getMessage()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="iris.harness.context_manager"):
        m.build(one_result(big))
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_failing_save_with_small_budget_raises():
    size = sum(message_tokens(x) for x in manager().build(one_result("ok")))
    m = manager(ContextPolicy(max_tokens=size + 50, max_tool_result_tokens=500), archive=FailingArchive(500))
    with pytest.raises(ContextBudgetExceeded):
        m.build(one_result(text_of(600)))


def test_two_runs_on_one_manager():
    m = manager(POLICY)
    first = tool_message(m.build(one_result(text_of(600), run_id="r1"))).content
    assert "arc-1" in first
    m.build(run([]))
    m.start("second", at=AT)
    assert m.measures.requests == ()
    msgs = m.build(one_result("tiny", cid="z", run_id="r2"))
    assert all(first not in x.content and "hello" not in x.content for x in msgs)
    assert m._archive.read("arc-1", 0, 1)
    out = tool_message(m.build(one_result(text_of(600), cid="z", run_id="r3"))).content
    assert "arc-2" in out
    assert len(m.measures.requests) == 2


# --- several Runs in one Conversation ---

LATER = datetime.fromisoformat("2026-12-18T11:00:00+01:00")
SECOND = "Current date and time: Friday 2026-12-18T11:00:00+01:00\n\nsecond"
RISKS = {"note": RiskLevel.SIDE_EFFECT, "send": RiskLevel.CRITICAL, "read": RiskLevel.READ_ONLY}


def finished(
    turns: list[Turn], text: str = "answer", reason: StopReason = StopReason.COMPLETED, run_id: str = "r1"
) -> AgentRun:
    return AgentRun(run_id, turns, text, reason, Usage(0, 0), AT, AT)


def open_run(turns: list[Turn] | None = None) -> AgentRun:
    return AgentRun("r2", turns or [], None, None, Usage(0, 0), LATER, None)


def turn(*calls: tuple[str, str, str | None], index: int = 1) -> Turn:
    """A handled Turn: one (tool name, content, error) per call."""
    ids = [f"{index}-{i}" for i in range(len(calls))]
    return Turn(
        index,
        [call(i, name) for i, (name, _, _) in zip(ids, calls)],
        [ToolResult(i, content, error) for i, (_, content, error) in zip(ids, calls)],
        None,
    )


def second_context(first: AgentRun, *, protected: bool = False, **kw) -> list[Message]:
    m = manager(**kw)
    m.keep(first, protected=protected)
    m.start("second", at=LATER)
    return m.build(open_run())


def shape(messages: list[Message]) -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in messages]


def test_second_run_sees_the_first():
    first = finished([turn(("note", "saved", None)), Turn(2, [], [], "answer")])
    msgs = second_context(first)
    assert shape(msgs) == [
        ("system", "ID"), ("user", USER), ("assistant", ""), ("tool", "saved"),
        ("assistant", "answer"), ("user", SECOND),
    ]
    assert msgs[2].tool_calls == first.turns[0].proposed_calls
    assert msgs[3].tool_call_id == msgs[2].tool_calls[0].id


def test_three_runs_in_order_and_extra_before_the_open_request():
    m = manager()
    m.keep(finished([Turn(1, [], [], "one")], "one"))
    m.start("second", at=LATER)
    m.keep(finished([Turn(1, [], [], "two")], "two", run_id="r2"))
    m.start("third", at=LATER)
    msgs = m.build(open_run([turn(("note", "ok", None))]), [Message("user", "extra")])
    assert [x.content.split("\n")[-1] for x in msgs] == [
        "ID", "hello", "one", "second", "two", "extra", "third", "", "ok",
    ]


def test_final_message_follows_a_turn_with_outcomes():
    msgs = second_context(finished([turn(("note", "saved", None))], "limit reached", StopReason.MAX_TURNS))
    assert shape(msgs)[2:] == [
        ("assistant", ""), ("tool", "saved"), ("assistant", "limit reached"), ("user", SECOND),
    ]


def test_calls_never_handled_are_left_out():
    unhandled = Turn(2, [call("never", "send")], [], "let me try again")
    msgs = second_context(finished([turn(("send", "", "DENIED")), unhandled], "not sent", StopReason.DENIED))
    assert [m.role for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert (msgs[4].content, msgs[4].tool_calls) == ("not sent", [])
    assert all(c.id != "never" for m in msgs for c in m.tool_calls)
    assert all("try again" not in m.content for m in msgs)


def test_run_stopped_with_no_turns():
    msgs = second_context(finished([], "model unreachable", StopReason.ERROR))
    assert shape(msgs)[1:] == [("user", USER), ("assistant", "model unreachable"), ("user", SECOND)]


@pytest.mark.parametrize("protected", [True, False])
def test_second_run_reuses_the_whole_last_request(protected):
    m = manager(risk=RISKS.get)
    m.offer(TOOLS)
    handled = turn(("note", "saved", None))
    m.build(run([]))
    m.build(run([handled]))
    m.keep(finished([handled, Turn(2, [], [], "answer")]), protected=protected)
    m.start("second", at=LATER)
    m.build(open_run())
    r = m.measures.requests
    assert len(r) == 3
    assert r[2].reused == r[1].tokens < r[2].tokens


def test_start_without_keep_goes_back_to_the_last_keep():
    m = manager()
    m.build(run([]))
    m.keep(finished([Turn(1, [], [], "answer")]))
    kept = m.measures
    m.start("dropped", at=LATER)
    m.build(open_run([turn(("note", "dropped too", None))]))
    assert len(m.measures.requests) == 2
    m.start("second", at=LATER)
    assert m.measures == kept
    msgs = m.build(open_run())
    assert all("dropped" not in x.content for x in msgs)
    assert m.measures.requests[1].reused == kept.requests[0].tokens


@pytest.mark.parametrize("protected", [True, False])
def test_request_pinned_while_open_then_only_if_protected(protected):
    msgs = second_context(finished([Turn(1, [], [], "answer")]), protected=protected)
    assert [m.pinned for m in msgs] == [True, protected, False, True]


@pytest.mark.parametrize(
    ("calls", "with_risk", "without_risk"),
    [
        ([("send", "", "DENIED"), ("note", "saved", None)], True, True),
        ([("send", "sent", None), ("read", "x", None)], True, True),
        ([("send", "", "boom")], False, False),
        ([("note", "saved", None)], False, True),
        ([("read", "x", None)], False, True),
    ],
)
def test_protected_turns_are_pinned_whole(calls, with_risk, without_risk):
    for kw, expected in (({"risk": RISKS.get}, with_risk), ({}, without_risk)):
        open_turn = manager(**kw).build(run([turn(*calls)]))[2:]
        assert [m.pinned for m in open_turn] == [expected] * (1 + len(calls))
        kept = second_context(finished([turn(*calls)]), **kw)[2:-1]
        assert [m.pinned for m in kept] == [expected] * (1 + len(calls)) + [False]


@pytest.mark.parametrize(
    "calls", [[("send", text_of(600), None)], [("read", text_of(600), None), ("send", "", "DENIED")]]
)
def test_protected_turn_keeps_its_results_whole(calls):
    m = manager(POLICY, risk=RISKS.get)
    assert tool_message(m.build(run([turn(*calls)]))).content == text_of(600)
    assert m._archive._entries == {}


def test_denied_turn_keeps_its_results_whole_without_risk():
    m = manager(POLICY)
    denied = turn(("read", text_of(600), None), ("send", "", "DENIED"))
    assert tool_message(m.build(run([denied]))).content == text_of(600)
    assert m._archive._entries == {}


@pytest.mark.parametrize("risk", [None, RISKS.get])
def test_oversized_read_only_result_becomes_an_excerpt(risk):
    m = manager(POLICY, risk=risk)
    big = turn(("read", text_of(600), None))
    out = tool_message(m.build(run([big]))).content
    assert out.startswith("[archived result arc-1")
    m.keep(finished([big]))
    m.start("second", at=LATER)
    assert tool_message(m.build(open_run())).content == out
    assert len(m._archive._entries) == 1


def test_keep_needs_an_open_request():
    with pytest.raises(RuntimeError):
        ContextManager("ID").keep(finished([]))
    m = manager()
    m.keep(finished([]))
    with pytest.raises(RuntimeError):
        m.keep(finished([]))
    with pytest.raises(RuntimeError):
        m.build(open_run())


@pytest.mark.parametrize(("text", "reason"), [(None, StopReason.ERROR), ("answer", None)])
def test_keep_refuses_an_unfinished_run_and_leaves_it_open(text, reason):
    m = manager()
    with pytest.raises(ValueError):
        m.keep(finished([], text, reason))
    assert len(m.build(run([]))) == 2


# --- a change of Mode in a Conversation ---


def mode_registry(archive: ContextArchive, *tools: str):
    return Mode("m", "identity", "identity", frozenset(tools)).equip(build_registry(Store(), archive))


def answered(m: ContextManager, request: str, *turns: Turn) -> None:
    """One Run of the Conversation, its request built and kept."""
    m.start(request, at=AT)
    m.build(run(list(turns)))
    m.keep(AgentRun("r1", list(turns), f"answer to {request}", StopReason.COMPLETED, Usage(0, 0), AT, AT))


def test_the_prefix_after_a_change_of_mode_is_the_new_one_in_consecutive_requests():
    m = ContextManager("OLD", ContextPolicy(always_include=("A",)))
    answered(m, "first")
    m.change_system("NEW")
    m.start("hello", at=AT)
    first = m.build(run([]))
    second = m.build(run(two_turns()))
    assert [x.content for x in first[:2]] == ["NEW", "A"]
    assert second[:2] == first[:2] and first[0] == Message("system", "NEW", pinned=True)


def test_a_change_of_mode_leaves_the_date_with_each_request():
    m = ContextManager("OLD")
    answered(m, "hello")
    m.change_system("NEW")
    m.start("hello", at=AT)
    messages = m.build(run([]))
    assert messages[0].content == "NEW"  # no date in the identity
    assert [x.content for x in messages if x.role == "user"] == [USER, USER]


def test_the_conversation_goes_on_in_another_mode():
    archive = ContextArchive(500)
    worn = [mode_registry(archive, "search_web", "save_note")]
    m = ContextManager(
        "OLD identity", ContextPolicy(max_tool_result_tokens=500), archive, risk=lambda name: worn[0].risk(name)
    )
    long = "\n".join(f"line {i} of the result" for i in range(200))
    answered(m, "first", Turn(1, [call("c1", "search_web")], [ToolResult("c1", long, None)], None))
    answered(m, "second")
    worn[0] = mode_registry(archive, "save_note")
    m.change_system("NEW identity")
    m.start("third", at=AT)
    messages = m.build(run([]))

    contents = [x.content for x in messages]
    assert contents[0] == "NEW identity" and [x.role for x in messages].count("system") == 1
    assert not any("OLD identity" in c for c in contents)
    assert [c.split("\n\n")[1] for x, c in zip(messages, contents) if x.role == "user"] == ["first", "second", "third"]
    assert "answer to first" in contents and "answer to second" in contents
    assert any(c.startswith("[archived result arc-1:") for c in contents)
    read = worn[0].execute(ToolCall("c2", "read_archive", '{"ref": "arc-1", "offset": 199}'))
    assert read.error is None and "line 199 of the result" in read.content


def test_no_change_of_mode_during_a_run():
    m = manager()
    with pytest.raises(RuntimeError):
        m.change_system("NEW")
    assert m.build(run([]))[0].content == "ID"


def test_a_request_dropped_leaves_nothing_and_lets_the_mode_change():
    m = manager()
    m.build(run([]))
    m.drop()
    assert m.conversation() == [] and m.measures == ContextMeasures()
    with pytest.raises(RuntimeError):
        m.build(run([]))
    m.change_system("NEW")
    m.start("again", at=AT)
    assert [x.content for x in m.build(run([]))][0] == "NEW" and len(m.build(run([]))) == 2


def test_dropping_with_no_request_open_changes_nothing():
    m = ContextManager("ID")
    answered(m, "hello")
    before, measures = m.conversation(), m.measures
    m.drop()
    assert m.conversation() == before and m.measures == measures
