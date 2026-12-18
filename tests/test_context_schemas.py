import dataclasses
import json

import pytest

from iris.schemas.context import (
    MIN_TOOL_RESULT_TOKENS,
    ContextBudgetExceeded,
    ContextMeasures,
    ContextPolicy,
    Message,
    RequestMeasure,
    as_provider_dict,
    measures_as_dict,
)
from iris.schemas.llm import ToolCall


def test_field_order_and_defaults():
    assert [f.name for f in dataclasses.fields(Message)] == [
        "role", "content", "tool_call_id", "pinned", "tool_calls"]
    assert [f.name for f in dataclasses.fields(ContextPolicy)] == [
        "max_tokens", "compact_threshold", "always_include", "keep_recent",
        "max_tool_result_tokens"]
    m = Message("user", "x")
    assert (m.tool_call_id, m.pinned, m.tool_calls) == (None, False, [])
    p = ContextPolicy()
    assert (p.max_tokens, p.compact_threshold, p.always_include, p.keep_recent,
            p.max_tool_result_tokens) == (100_000, 0.8, (), 6, 2_000)
    assert MIN_TOOL_RESULT_TOKENS == 500


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Message("user", "x").content = "y"
    with pytest.raises(dataclasses.FrozenInstanceError):
        ContextPolicy().max_tokens = 1


def test_default_tool_calls_not_shared():
    assert Message("user", "a").tool_calls is not Message("user", "b").tool_calls


def test_as_provider_dict():
    assert as_provider_dict(Message("system", "s", pinned=True)) == {"role": "system", "content": "s"}
    assert as_provider_dict(Message("user", "u", tool_call_id="x")) == {"role": "user", "content": "u"}
    assert as_provider_dict(Message("tool", "r", tool_call_id="c1")) == {
        "role": "tool", "content": "r", "tool_call_id": "c1"}
    call = ToolCall("c1", "n", "{}")
    assert as_provider_dict(Message("assistant", "", tool_calls=[call])) == {
        "role": "assistant", "content": "", "tool_calls": [call]}
    assert "tool_calls" not in as_provider_dict(Message("assistant", "hi"))


@pytest.mark.parametrize("kwargs", [
    {"max_tokens": 0}, {"compact_threshold": -0.1}, {"compact_threshold": 1.1},
    {"keep_recent": -1}, {"max_tool_result_tokens": 499},
])
def test_policy_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        ContextPolicy(**kwargs)


def test_policy_accepts_minimum():
    assert ContextPolicy(max_tool_result_tokens=500).max_tool_result_tokens == 500


def test_budget_exceeded():
    error = ContextBudgetExceeded(1234, 1000)
    assert (error.needed, error.budget) == (1234, 1000)
    assert str(error) == "context budget of 1000 tokens exceeded: about 1234 needed"


def test_measures():
    measures = ContextMeasures((RequestMeasure(10, 0), RequestMeasure(25, 10)))
    assert (measures.peak, measures.total) == (25, 35)
    data = measures_as_dict(measures)
    assert data == {"requests": [{"tokens": 10, "reused": 0}, {"tokens": 25, "reused": 10}],
                    "peak": 25, "total": 35}
    json.dumps(data)
    empty = ContextMeasures()
    assert (empty.peak, empty.total) == (0, 0)
