import ast
import logging
import pathlib
from datetime import datetime, timedelta, timezone

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness.loop import AgentLoop
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.llm import Usage
from iris.schemas.run import StopReason
from iris.tools import build_registry

START = datetime(2026, 12, 18, 10, 0, tzinfo=timezone(timedelta(hours=1)))
SEARCH = ("search_web", {"query": "iris"})
NOTE = ("save_note", {"content": "found it"})
MESSAGE = ("send_message", {"to": "marta", "text": "Arrivo alle 8"})


class Ask:
    def __init__(self, reply=True):
        self.reply = reply
        self.asked = []

    def __call__(self, description):
        self.asked.append(description)
        return self.reply


def make(steps, *, reply=True, clock=None, on_turn=None, **limits):
    store = Store()
    registry = build_registry(store)
    ask = Ask(reply)
    provider = ScriptedProvider(steps)
    clock = clock or FakeClock(START)
    controller = TurnController(clock=clock, **limits)
    loop = AgentLoop(
        provider, registry, ApprovalGate(registry, ask), "You are IRIS.",
        controller=controller, on_turn=on_turn,
    )
    return loop, provider, store, ask, clock


def test_two_step_task_completes_in_three_turns():
    loop, provider, store, _, _ = make([calls(SEARCH), calls(NOTE), answer("All done")])
    before = len(store.list_notes())
    run = loop.run("find iris and note it")
    assert len(run.turns) == 3
    assert run.stop_reason is StopReason.COMPLETED
    assert run.final_message == "All done"
    assert len(provider.requests) == 3
    assert len(store.list_notes()) == before + 1


def test_third_request_holds_the_whole_conversation_in_order():
    loop, provider, _, _, _ = make([calls(SEARCH), calls(NOTE), answer("ok")])
    run = loop.run("find iris and note it")
    messages, tools = provider.requests[2]
    assert [m["role"] for m in messages] == [
        "system", "user", "assistant", "tool", "assistant", "tool",
    ]
    assert messages[0]["content"] == "You are IRIS."
    assert messages[1]["content"] == "find iris and note it"
    assert messages[2]["tool_calls"] == run.turns[0].proposed_calls
    assert messages[4]["tool_calls"] == run.turns[1].proposed_calls
    assert messages[3]["tool_call_id"] == run.turns[0].proposed_calls[0].id
    assert messages[5]["tool_call_id"] == run.turns[1].proposed_calls[0].id
    assert tools


def test_answer_at_once_is_one_turn():
    loop, provider, _, _, _ = make([answer("hi")])
    run = loop.run("hello")
    assert len(run.turns) == 1
    assert run.stop_reason is StopReason.COMPLETED
    assert len(provider.requests) == 1


def test_message_proposed_at_turn_two_and_denied_is_not_sent():
    loop, _, store, ask, _ = make(
        [calls(SEARCH), calls(MESSAGE), answer("not sent")], reply=False
    )
    before = len(store.list_messages())
    run = loop.run("tell Marta")
    assert len(ask.asked) == 1
    assert len(store.list_messages()) == before
    assert run.turns[1].results[0].error == "DENIED"


def test_failing_tool_error_reaches_next_request_and_run_goes_on():
    loop, provider, _, _, _ = make([calls(("search_web", {})), answer("sorry")])
    run = loop.run("go")
    assert run.stop_reason is StopReason.COMPLETED
    assert run.turns[0].results[0].error is not None
    assert provider.requests[1][0][-1]["content"].startswith("ERROR: ")


def test_truncated_answer_with_calls_runs_nothing_and_goes_on():
    loop, provider, store, _, _ = make(
        [calls(NOTE, finish_reason="length"), answer("retry later")]
    )
    before = len(store.list_notes())
    run = loop.run("note")
    assert len(store.list_notes()) == before
    assert "incomplete" in provider.requests[1][0][-1]["content"]
    assert run.stop_reason is StopReason.COMPLETED
    assert len(run.turns) == 2


def test_max_turns_three_with_endless_search():
    loop, provider, _, _, _ = make([calls(SEARCH)], max_turns=3)
    run = loop.run("search forever")
    assert len(run.turns) == 3
    assert len(provider.requests) == 3
    assert run.stop_reason is StopReason.MAX_TURNS
    assert run.stop_detail == "limit of 3 turns"
    assert run.final_message.startswith(
        "I stopped before finishing: the limit of 3 turns was reached.\nWhat happened:\n"
    )
    assert run.final_message.count("search_web: done") == 3


def test_max_turns_one_runs_the_search_then_stops():
    loop, provider, _, _, _ = make([calls(SEARCH)], max_turns=1)
    run = loop.run("search")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.MAX_TURNS
    assert "search_web: done" in run.final_message


def test_max_seconds_stops_before_the_second_request():
    clock = FakeClock(START)
    loop, provider, _, _, _ = make(
        [calls(SEARCH), answer("late")], clock=clock,
        on_turn=lambda t: clock.advance(61), max_seconds=60,
    )
    run = loop.run("slow")
    assert len(run.turns) == 1
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.MAX_TIME
    assert "limit of 60 seconds was reached" in run.final_message


def test_max_tokens_stops_after_first_answer():
    loop, provider, _, _, _ = make(
        [calls(SEARCH, usage=Usage(900, 200)), answer("x")], max_tokens=1000
    )
    run = loop.run("costly")
    assert len(run.turns) == 1
    assert run.stop_reason is StopReason.MAX_COST
    assert run.usage == Usage(900, 200)
    assert "limit of 1000 tokens was reached" in run.final_message


def test_no_time_or_token_limit_lets_a_long_run_finish():
    clock = FakeClock(START)
    big = Usage(200_000, 0)
    steps = [calls(SEARCH, usage=big)] * 4 + [answer("finally", usage=big)]
    loop, _, _, _, _ = make(steps, clock=clock, on_turn=lambda t: clock.advance(2000))
    run = loop.run("long")
    assert len(run.turns) == 5
    assert run.stop_reason is StopReason.COMPLETED
    assert run.usage == Usage(1_000_000, 0)
    assert (run.ended_at - run.started_at) >= timedelta(hours=2)


def test_trace_fields_per_turn_and_summed_usage():
    loop, _, _, _, _ = make(
        [calls(SEARCH, usage=Usage(10, 5)), answer("done", usage=Usage(20, 7))]
    )
    run = loop.run("go")
    first, second = run.turns
    assert [t.index for t in run.turns] == [1, 2]
    assert len(first.proposed_calls) == 1 and len(first.results) == 1
    assert first.message is None
    assert first.usage == Usage(10, 5) and first.finish_reason == "tool_calls"
    assert second.proposed_calls == [] and second.results == []
    assert second.message == "done" and second.finish_reason == "stop"
    assert run.usage == Usage(30, 12)


def test_two_runs_differ_and_duration_is_end_minus_start():
    clock = FakeClock(START, timedelta(seconds=1))
    loop, _, _, _, _ = make([answer("a")], clock=clock)
    one, two = loop.run("x"), loop.run("x")
    assert one.run_id != two.run_id
    assert one.ended_at > one.started_at
    assert two.started_at > one.started_at


def test_fixed_clock_gives_that_instant_for_both_times():
    loop, _, _, _, _ = make([answer("a")])
    run = loop.run("x")
    assert run.started_at == START and run.ended_at == START


def test_on_turn_receives_each_turn_and_its_failure_is_logged(caplog):
    seen = []

    def on_turn(turn):
        seen.append(turn)
        raise RuntimeError("boom")

    loop, _, _, _, _ = make([calls(SEARCH), answer("ok")], on_turn=on_turn)
    with caplog.at_level(logging.ERROR):
        run = loop.run("go")
    assert seen == run.turns
    assert run.stop_reason is StopReason.COMPLETED
    assert "boom" in caplog.text


def test_on_turn_keyboard_interrupt_propagates():
    def on_turn(turn):
        raise KeyboardInterrupt

    loop, _, _, _, _ = make([answer("ok")], on_turn=on_turn)
    with pytest.raises(KeyboardInterrupt):
        loop.run("go")


def test_blank_answer_gets_program_text():
    loop, _, _, _, _ = make([calls(SEARCH), answer("  ")])
    run = loop.run("go")
    assert run.final_message == "The model gave no answer text. What happened:\nsearch_web: done"


def test_blank_answer_without_calls_says_no_action():
    loop, _, _, _, _ = make([answer("")])
    run = loop.run("go")
    assert run.final_message == "The model gave no answer text. What happened:\nNo action was taken."


def test_loop_reaches_tools_only_through_handle_calls():
    source = pathlib.Path(__import__("iris.harness.loop", fromlist=["x"]).__file__).read_text()
    assert ".execute(" not in source
    names = {n.attr for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)}
    assert "execute" not in names
