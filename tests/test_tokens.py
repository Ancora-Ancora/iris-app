import json

from iris.harness.tokens import estimate, message_tokens, tools_tokens
from iris.schemas.context import Message
from iris.schemas.llm import ToolCall


def test_estimate_is_ceil_of_utf8_bytes_over_three():
    assert estimate("a" * 300) == 100
    assert estimate("€" * 100) == 100
    assert estimate("") == 0
    assert estimate("ab") == 1
    assert estimate("\udcff") == 1


def test_message_costs_four_plus_content():
    assert message_tokens(Message("user", "a" * 30)) == 14


def test_tool_message_adds_its_call_id():
    assert message_tokens(Message("tool", "a" * 30, tool_call_id="c" * 6)) == 4 + 10 + 2


def test_calls_cost_four_plus_id_name_arguments():
    call = ToolCall(id="c" * 3, name="n" * 6, arguments="a" * 9)
    message = Message("assistant", "a" * 3, tool_calls=[call])
    assert message_tokens(message) == 4 + 1 + (4 + 1 + 2 + 3)


def test_tools_tokens_sums_json_of_declarations():
    decl = {"name": "é", "x": [1]}
    other = {"a": "b"}
    expected = estimate(json.dumps(decl, ensure_ascii=False)) + estimate(
        json.dumps(other, ensure_ascii=False)
    )
    assert tools_tokens([decl, other]) == expected
    assert tools_tokens([]) == 0
