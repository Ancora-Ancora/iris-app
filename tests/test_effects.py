from iris.effects import turn_line
from iris.harness.tool_turn import DENIED
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import Turn
from iris.schemas.tools import ToolResult


def turn(calls, results):
    return Turn(2, calls, results, None, Usage(1, 1), "tool_calls")


def test_answer_turn():
    assert turn_line(Turn(3, [], [], "hi", Usage(1, 1), "stop")) == "turn 3: answer"


def test_done_denied_failed_and_not_run_statuses():
    calls = [ToolCall("a", "search_web", "{}"), ToolCall("b", "send_message", "{}"),
             ToolCall("c", "save_note", "{}"), ToolCall("d", "recall", "{}")]
    results = [ToolResult("a", "ok", None), ToolResult("b", "", DENIED),
               ToolResult("c", "", "boom")]
    line = turn_line(turn(calls, results))
    assert line == (
        "turn 2: search_web done, send_message denied, save_note failed, recall not run"
    )


def test_tool_name_is_one_line():
    call = ToolCall("a", "bad\nname", "{}")
    assert turn_line(turn([call], [ToolResult("a", "ok", None)])) == "turn 2: bad name done"
