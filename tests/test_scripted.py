import json
from datetime import datetime, timedelta

import pytest

from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.schemas.llm import Usage


def test_answer_and_calls_helpers():
    a = answer("hi")
    assert (a.content, a.tool_calls, a.finish_reason, a.usage) == ("hi", [], "stop", Usage(10, 5))
    c = calls(("a", {"x": 1}), ("b", {}))
    assert c.finish_reason == "tool_calls"
    assert [t.name for t in c.tool_calls] == ["a", "b"]
    assert json.loads(c.tool_calls[0].arguments) == {"x": 1}
    assert isinstance(c.tool_calls[0].arguments, str)
    ids = [t.id for t in c.tool_calls] + [t.id for t in calls(("a", {})).tool_calls]
    assert len(set(ids)) == 3 and all(i.startswith("call_") for i in ids)


def test_plays_steps_then_repeats_last():
    p = ScriptedProvider([answer("one"), answer("two")])
    assert isinstance(p, LLMProvider)
    assert [p.complete([]).content for _ in range(4)] == ["one", "two", "two", "two"]


def test_raises_provider_error_step():
    p = ScriptedProvider([answer("ok"), ProviderError("down")])
    p.complete([])
    with pytest.raises(ProviderError, match="down"):
        p.complete([])


def test_records_copy_of_messages_and_tools():
    p = ScriptedProvider([answer("x")])
    msgs = [{"role": "user", "content": "a"}]
    tools = [{"name": "t"}]
    p.complete(msgs, tools)
    msgs.append({"role": "user", "content": "b"})
    assert p.requests == [([{"role": "user", "content": "a"}], tools)]
    p.complete(msgs)
    assert p.requests[1][1] is None


def test_fake_clock_step_and_advance():
    t0 = datetime(2026, 1, 1)
    c = FakeClock(t0, timedelta(seconds=2))
    assert c() == t0
    assert c() == t0 + timedelta(seconds=2)
    c.advance(10)
    assert c() == t0 + timedelta(seconds=14)
    assert FakeClock(t0)() == FakeClock(t0)() == t0
