import dataclasses

import pytest

from iris.schemas.llm import FINISH_REASONS, LLMResponse, ToolCall, Usage


def test_response_holds_content_usage_and_finish():
    usage = Usage(3, 4)
    r = LLMResponse(content="hi", tool_calls=[], usage=usage, finish_reason="stop")
    assert r.content == "hi"
    assert r.usage is usage
    assert r.usage.input_tokens == 3
    assert r.usage.output_tokens == 4
    assert r.finish_reason == "stop"


def test_response_builds_positionally_in_contract_order():
    usage = Usage(1, 2)
    call = ToolCall("c1", "lookup", "{}")
    r = LLMResponse("x", [call], usage, "tool_calls")
    assert r.content == "x"
    assert r.tool_calls == [call]
    assert r.usage is usage
    assert r.finish_reason == "tool_calls"


def test_tool_calls_has_no_default():
    with pytest.raises(TypeError):
        LLMResponse(content="x", usage=Usage(1, 2), finish_reason="stop")


def test_response_is_immutable():
    r = LLMResponse(content="x", tool_calls=[], usage=Usage(1, 2), finish_reason="stop")
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.content = "y"
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.usage.input_tokens = 9
    with pytest.raises(dataclasses.FrozenInstanceError):
        ToolCall("c1", "f", "{}").name = "g"


def test_tool_call_arguments_is_raw_json_string():
    assert ToolCall("c1", "f", '{"a": 1}').arguments == '{"a": 1}'


def test_finish_reasons_vocabulary():
    assert FINISH_REASONS == ("stop", "length", "tool_calls", "content_filter", "other")
