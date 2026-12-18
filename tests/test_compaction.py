from iris.harness.compaction import (
    action_line,
    groups,
    handoff_message,
    is_pending,
    pending_request,
    render,
    split,
    summary_message,
    summary_request,
)
from iris.harness.tokens import message_tokens
from iris.harness.tool_turn import Outcome
from iris.schemas.context import Handoff, Message
from iris.schemas.llm import ToolCall
from iris.schemas.tools import ToolResult


def call(i: str, name: str = "save_note", arguments: str = "{}") -> ToolCall:
    return ToolCall(i, name, arguments)


def outcome_msg(i: str, content: str = "ok", pinned: bool = False) -> Message:
    return Message("tool", content, tool_call_id=i, pinned=pinned)


def turn(ids: list[str]) -> list[Message]:
    return [Message("assistant", "", tool_calls=[call(i) for i in ids])] + [
        outcome_msg(i) for i in ids
    ]


def test_groups_sizes():
    messages = [Message("user", "q"), *turn(["a", "b", "c"]), Message("assistant", "done")]
    assert [len(g) for g in groups(messages)] == [1, 4, 1]
    assert groups([]) == []


def test_is_pending():
    complete, = groups(turn(["a", "b"]))
    assert not is_pending(complete)
    assert is_pending(complete[:-1])
    assert not is_pending([Message("user", "q")])


def test_is_pending_counts_per_call_id():
    group = [Message("assistant", "", tool_calls=[call("a"), call("a")]), outcome_msg("a")]
    assert is_pending(group)
    assert not is_pending([*group, outcome_msg("a")])


def test_split_recent_extends_to_group_start():
    messages = [Message("system", "s"), Message("user", "q"), *turn(["a", "b", "c"]),
                Message("assistant", "done")]
    result = split(messages, 3)
    assert result.head == [messages[0]]
    assert result.recent == messages[2:]
    assert result.replaced == [messages[1]]
    assert result.kept == []


def test_split_extremes():
    messages = [Message("system", "s"), Message("system", "t"), Message("user", "q"),
                Message("assistant", "a")]
    none = split(messages, 0)
    assert none.recent == [] and none.head == messages[:2] and none.replaced == messages[2:]
    everything = split(messages, 99)
    assert everything.recent == messages[2:] and everything.replaced == []
    assert everything.head == messages[:2]


def test_split_pending_and_pinned_groups_are_kept_whole():
    pending = turn(["p1", "p2"])[:-1]
    pinned = [turn(["x1", "x2"])[0], outcome_msg("x1"), outcome_msg("x2", pinned=True)]
    plain = [Message("user", "old"), Message("assistant", "old answer")]
    tail = [Message("user", "new")]
    messages = [*plain, *pending, *pinned, *tail]
    result = split(messages, 1)
    assert result.recent == tail
    assert result.kept == [*pending, *pinned]
    assert result.replaced == plain


def test_split_same_call_id_stays_with_its_call():
    messages = [Message("user", "q"),
                Message("assistant", "", tool_calls=[call("a"), call("a")]),
                outcome_msg("a", "1"), outcome_msg("a", "2", pinned=True)]
    result = split(messages, 0)
    assert result.kept == messages[1:]
    assert result.replaced == messages[:1]


def test_split_keeps_group_with_fewer_outcomes_than_calls():
    messages = [Message("user", "q"),
                Message("assistant", "", tool_calls=[call("a"), call("a")]), outcome_msg("a")]
    result = split(messages, 0)
    assert result.kept == messages[1:] and result.replaced == messages[:1]


def test_render_literal():
    messages = [Message("user", "hi"),
                Message("assistant", "saving", tool_calls=[call("a", "save_note", '{"x": 1}')]),
                outcome_msg("a", "saved")]
    assert render(messages) == (
        '--- user ---\nhi\n--- assistant ---\nsaving\ncall save_note({"x": 1})\n'
        "--- tool ---\nsaved"
    )


def test_summary_message_literals():
    message = summary_message("They agreed.", ["arc-1", "arc-3"])
    assert message == Message(
        "user",
        "[summary of the earlier conversation, written by the model. The original is archived: "
        "arc-1, arc-3; read details with read_archive]\nThey agreed.",
    )
    assert message.pinned is False


def test_handoff_message_empty():
    handoff = Handoff("the goal", [], None, [], "arc-9")
    assert handoff_message(handoff, goal_below=True) == Message(
        "user",
        "[restart: the conversation goes on from a clean context. The previous one is archived "
        "whole: arc-9; read details with read_archive]\n"
        "Goal: the request in progress, below.\n"
        "Already done (from the record):\n- nothing\n"
        "Produced:\n- nothing\n"
        "Left to do: not available.",
    )


def test_handoff_message_full():
    done = action_line(Outcome(call("a", "save_note", '{"c": 1}'), ToolResult("a", "x")))
    handoff = Handoff("book a room", [done], "Call the hotel.\nPay.",
                      ["- arc-4", "- note-2"], "arc-9")
    text = handoff_message(handoff, goal_below=False).content
    assert text == (
        "[restart: the conversation goes on from a clean context. The previous one is archived "
        "whole: arc-9; read details with read_archive]\n"
        "Goal: book a room\n"
        f"Already done (from the record):\n{done}\n"
        "Produced:\n- arc-4\n- note-2\n"
        "Left to do (the model's estimate, not verified):\nCall the hotel.\nPay."
    )
    assert handoff_message(handoff, goal_below=False).role == "user"
    assert not handoff_message(handoff, goal_below=False).pinned


def test_action_line_short_and_statuses():
    ok = Outcome(call("a", "save_note", '{"c": 1}'), ToolResult("a", "x"))
    assert action_line(ok) == '- save_note({"c": 1}): done'
    failed = Outcome(call("a"), ToolResult("a", "", error="boom"))
    assert action_line(failed).endswith(": failed")
    denied = Outcome(call("a"), ToolResult("a", "", error="DENIED"))
    assert action_line(denied).endswith(": denied")


def test_action_line_long_arguments_and_newlines():
    long = Outcome(call("a", "save_note", "x" * 5000), ToolResult("a", "x"))
    line = action_line(long)
    assert len(line) == 200
    assert line.endswith("): done") and "…" in line
    multi = Outcome(call("a", "save_note", '{"a":\n"b\n\nc"}'), ToolResult("a", "x"))
    assert "\n" not in action_line(multi)


def test_action_line_is_bounded_with_a_long_name():
    long = Outcome(call("a", "n" * 300, "x" * 5000), ToolResult("a", "", error="boom"))
    line = action_line(long)
    assert len(line) <= 200 and line.endswith("): failed")
    assert line.startswith("- " + "n" * 79 + "…(")


def test_summary_request_shape():
    messages = [Message("user", "hi"), Message("assistant", "hello")]
    system, user = summary_request(messages)
    assert system.role == "system" and "300 words" in system.content
    assert user.role == "user" and user.content == render(messages)


def test_pending_request_fits_and_prefers_newest():
    messages = [Message("user", f"message {i} " + "w" * 60) for i in range(20)]
    full = pending_request("goal", messages, 10**9)
    assert len(full) == 2 and "100 words" in full[0].content
    assert full[1].content.endswith(render(messages[-1:]))
    limit = sum(message_tokens(m) for m in full) - 50
    request = pending_request("goal", messages, limit)
    assert sum(message_tokens(m) for m in request) <= limit
    shown = request[1].content
    assert "message 19" in shown and "message 0 " not in shown
    positions = [shown.index(f"message {i} ") for i in range(20) if f"message {i} " in shown]
    assert positions == sorted(positions)
    assert "goal" in shown


def test_no_pending_request_when_not_even_the_newest_message_fits():
    messages = [Message("user", "small"), Message("user", "x" * 1000)]
    newest = sum(message_tokens(m) for m in pending_request("goal", messages[1:], 10**9))
    assert "x" * 1000 in pending_request("goal", messages, newest)[1].content
    assert pending_request("goal", messages, newest - 1) is None
    assert pending_request("goal", [], 10**9) is None
