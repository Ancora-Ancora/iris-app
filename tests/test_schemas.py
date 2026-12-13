import dataclasses

import pytest

from iris.schemas.llm import FINISH_REASONS, LLMResponse, ToolCall, Usage


def test_response_holds_content_usage_and_finish():
    usage = Usage(3, 4)
    r = LLMResponse(content="hi", usage=usage, finish_reason="stop")
    assert r.content == "hi"
    assert r.usage is usage
    assert r.usage.input_tokens == 3
    assert r.usage.output_tokens == 4
    assert r.finish_reason == "stop"


def test_tool_calls_default_to_empty_list():
    a = LLMResponse(content="x", usage=Usage(1, 2), finish_reason="stop")
    b = LLMResponse(content="x", usage=Usage(1, 2), finish_reason="stop")
    assert a.tool_calls == []
    assert a.tool_calls is not b.tool_calls


def test_response_is_immutable():
    r = LLMResponse(content="x", usage=Usage(1, 2), finish_reason="stop")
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
