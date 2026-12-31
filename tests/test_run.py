import json
from dataclasses import FrozenInstanceError, fields, replace
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import TypeAdapter

from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn, run_as_dict
from iris.schemas.tools import ToolResult

TZ = timezone(timedelta(hours=1))


def make_run() -> AgentRun:
    turn = Turn(
        index=0,
        proposed_calls=[ToolCall("c1", "search", '{"q": "x"}')],
        results=[ToolResult("c1", "found", None), ToolResult("c2", "", "boom")],
        message=None,
        usage=Usage(3, 4),
        finish_reason="tool_calls",
    )
    return AgentRun(
        run_id="r1",
        turns=[turn],
        final_message="done",
        stop_reason=StopReason.MAX_TURNS,
        usage=Usage(3, 4),
        started_at=datetime(2026, 12, 18, 10, 0, tzinfo=TZ),
        ended_at=datetime(2026, 12, 18, 10, 0, 5, tzinfo=TZ),
        stop_detail="limit of 1 turns",
    )


def test_stop_reason_values():
    assert [s.value for s in StopReason] == [
        "completed", "max_turns", "max_time", "max_cost", "error", "denied",
    ]
    assert StopReason.MAX_TIME == "max_time"


def test_field_order():
    assert [f.name for f in fields(Turn)] == [
        "index", "proposed_calls", "results", "message", "usage", "finish_reason",
    ]
    assert [f.name for f in fields(AgentRun)] == [
        "run_id", "turns", "final_message", "stop_reason", "usage",
        "started_at", "ended_at", "stop_detail",
    ]


def test_defaults():
    t = Turn(0, [], [], None)
    assert t.usage == Usage(0, 0)
    assert t.finish_reason == "stop"
    r = AgentRun("r", [], None, None, Usage(0, 0), datetime(2026, 1, 1), None)
    assert r.stop_detail is None


def test_frozen():
    with pytest.raises(FrozenInstanceError):
        make_run().run_id = "x"
    with pytest.raises(FrozenInstanceError):
        Turn(0, [], [], None).index = 1


def test_run_as_dict_is_json_ready():
    d = run_as_dict(make_run())
    text = json.dumps(d)
    assert '"started_at": "2026-12-18T10:00:00+01:00"' in text
    assert '"stop_reason": "max_turns"' in text
    assert d["usage"] == {"input_tokens": 3, "output_tokens": 4}
    turn = d["turns"][0]
    assert turn["proposed_calls"] == [{"id": "c1", "name": "search", "arguments": '{"q": "x"}'}]
    assert turn["results"][1] == {"call_id": "c2", "content": "", "error": "boom"}
    assert turn["finish_reason"] == "tool_calls"
    assert d["stop_detail"] == "limit of 1 turns"


def test_run_as_dict_in_progress():
    r = AgentRun("r", [], None, None, Usage(0, 0), datetime(2026, 1, 1), None)
    d = run_as_dict(r)
    assert d["stop_reason"] is None and d["ended_at"] is None
    json.dumps(d)


def test_a_record_says_approved_only_when_true():
    plain, yes = ToolResult("c1", "found", None), ToolResult("c2", "done", None, approved=True)
    run = replace(make_run(), turns=[replace(make_run().turns[0], results=[plain, yes])])
    results = run_as_dict(run)["turns"][0]["results"]
    assert results == [
        {"call_id": "c1", "content": "found", "error": None},
        {"call_id": "c2", "content": "done", "error": None, "approved": True},
    ]
    read = TypeAdapter(AgentRun).validate_json(json.dumps(run_as_dict(run)))
    assert read.turns[0].results == [plain, yes]
