import ast
import logging
import pathlib
from datetime import datetime, timedelta, timezone

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness.gateway import ProviderError
from iris.harness.loop import AgentLoop
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.llm import LLMResponse, Usage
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
        if isinstance(self.reply, list):
            return self.reply.pop(0)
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
    loop, provider, store, ask, _ = make([calls(SEARCH), calls(NOTE), answer("All done")])
    before = len(store.list_notes())
    run = loop.run("find iris and note it")
    assert len(run.turns) == 3
    assert [[c.name for c in t.proposed_calls] for t in run.turns] == [
        ["search_web"], ["save_note"], [],
    ]
    assert ask.asked == []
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
    assert run.final_message == "hi"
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
    loop, _, _, _, _ = make(steps, clock=clock, on_turn=lambda t: clock.advance(2500))
    run = loop.run("long")
    assert len(run.turns) == 5
    assert run.stop_reason is StopReason.COMPLETED
    assert run.usage == Usage(1_000_000, 0)
    assert (run.ended_at - run.started_at) >= timedelta(hours=3)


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
    step = timedelta(seconds=1)
    assert one.ended_at - one.started_at == step
    assert two.ended_at - two.started_at == step
    assert two.started_at > one.started_at


def test_fixed_clock_gives_that_instant_for_both_times():
    loop, _, _, _, _ = make([answer("a")])
    run = loop.run("x")
    assert run.started_at == START and run.ended_at == START
    assert run.started_at.utcoffset() == timedelta(hours=1)
    assert run.ended_at.utcoffset() == timedelta(hours=1)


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
    assert run.stop_reason is StopReason.COMPLETED
    assert run.final_message == "The model gave no answer text. What happened:\nNo action was taken."


def test_loop_reaches_tools_only_through_handle_calls():
    source = pathlib.Path(__import__("iris.harness.loop", fromlist=["x"]).__file__).read_text()
    assert ".execute(" not in source
    names = {n.attr for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)}
    assert "execute" not in names


def _length(content=""):
    return LLMResponse(
        content=content, tool_calls=[], usage=Usage(10, 5), finish_reason="length"
    )


FIXED = "The action was not performed: it was not approved."


def test_call_after_a_denied_one_still_runs():
    second = ("send_message", {"to": "luca", "text": "Ciao"})
    loop, provider, store, ask, _ = make(
        [calls(MESSAGE, NOTE, second), answer("done")], reply=[False, True]
    )
    notes, sent = len(store.list_notes()), len(store.list_messages())
    run = loop.run("go")
    assert len(store.list_notes()) == notes + 1
    assert len(store.list_messages()) == sent + 1
    assert run.turns[0].results[0].error == "DENIED"
    assert run.stop_reason is StopReason.DENIED
    assert len(ask.asked) == 2
    names = [m.name for m in store.list_messages()]
    assert any("Luca" in n for n in names)
    assert not any("Marta" in n for n in names)


def test_denial_ends_with_a_request_without_tools():
    loop, provider, _, _, _ = make(
        [calls(MESSAGE), answer("Non l'ho inviato")], reply=False
    )
    run = loop.run("tell Marta")
    assert provider.requests[-1][1] is None
    assert run.final_message == "Non l'ho inviato"
    assert run.stop_reason is StopReason.DENIED
    assert run.stop_detail is None
    assert len(run.turns) == 2
    assert run.turns[1].proposed_calls == []


def test_denial_post_request_is_reported_to_on_turn():
    seen = []
    loop, _, _, _, _ = make(
        [calls(MESSAGE), answer("no")], reply=False, on_turn=seen.append
    )
    run = loop.run("go")
    assert seen == run.turns and len(seen) == 2


def test_denial_at_last_turn_still_sends_final_request():
    loop, provider, _, _, _ = make(
        [calls(MESSAGE), answer("Non inviato")], reply=False, max_turns=1
    )
    run = loop.run("go")
    assert len(provider.requests) == 2
    assert provider.requests[1][1] is None
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == "Non inviato"


def test_denial_then_provider_error_gives_fixed_text():
    loop, _, _, _, _ = make([calls(MESSAGE), ProviderError("down")], reply=False)
    run = loop.run("go")
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == f"{FIXED}\nWhat happened:\nsend_message: denied"
    assert len(run.turns) == 1


def test_denial_then_provider_error_is_logged(caplog):
    loop, _, _, _, _ = make([calls(MESSAGE), ProviderError("down\nnow")], reply=False)
    with caplog.at_level(logging.WARNING, logger="iris.harness.loop"):
        run = loop.run("go")
    assert run.stop_detail is None
    assert [r.getMessage() for r in caplog.records] == [
        "final request after a denial failed: down now"
    ]


def test_post_denial_turn_records_the_calls_it_proposes_and_runs_none():
    loop, _, store, _, _ = make(
        [calls(MESSAGE), calls(NOTE, SEARCH)], reply=False
    )
    run = loop.run("go")
    last = run.turns[-1]
    assert [c.name for c in last.proposed_calls] == ["save_note", "search_web"]
    assert last.results == []
    assert store.list_notes() == Store().list_notes()


def test_denial_then_blank_answer_gives_fixed_text():
    loop, _, _, _, _ = make([calls(MESSAGE), answer("  ")], reply=False)
    run = loop.run("go")
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message.startswith(FIXED + "\nWhat happened:")


def test_denial_past_time_limit_sends_no_extra_request():
    clock = FakeClock(START)
    loop, provider, _, _, _ = make(
        [calls(MESSAGE), answer("late")], reply=False, clock=clock,
        on_turn=lambda t: clock.advance(61), max_seconds=60,
    )
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == f"{FIXED}\nWhat happened:\nsend_message: denied"


def test_denial_past_token_limit_sends_no_extra_request():
    loop, provider, _, _, _ = make(
        [calls(MESSAGE, usage=Usage(900, 200)), answer("x")], reply=False, max_tokens=1000
    )
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == f"{FIXED}\nWhat happened:\nsend_message: denied"


def test_denial_past_time_limit_at_the_turn_limit_sends_no_extra_request():
    clock = FakeClock(START)
    loop, provider, _, _, _ = make(
        [calls(MESSAGE), answer("late")], reply=False, clock=clock,
        on_turn=lambda t: clock.advance(61), max_turns=1, max_seconds=60,
    )
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == f"{FIXED}\nWhat happened:\nsend_message: denied"


def test_denial_past_token_limit_at_the_turn_limit_sends_no_extra_request():
    loop, provider, _, _, _ = make(
        [calls(MESSAGE, usage=Usage(900, 200)), answer("x")], reply=False,
        max_turns=1, max_tokens=1000,
    )
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == f"{FIXED}\nWhat happened:\nsend_message: denied"


def test_provider_error_after_two_turns_keeps_them():
    loop, _, store, _, _ = make(
        [calls(NOTE), calls(SEARCH), ProviderError("rate\nlimited")]
    )
    notes = len(store.list_notes())
    run = loop.run("go")
    assert run.stop_reason is StopReason.ERROR
    assert len(run.turns) == 2
    assert len(store.list_notes()) == notes + 1
    assert run.stop_detail == "rate limited"
    assert run.final_message == (
        "I stopped before finishing: the model could not be reached.\n"
        "What happened:\nsave_note: done\nsearch_web: done"
    )


def test_provider_error_at_first_request_has_no_turns():
    loop, _, _, _, _ = make([ProviderError("down")])
    run = loop.run("go")
    assert run.turns == []
    assert run.stop_reason is StopReason.ERROR
    assert run.final_message.endswith("What happened:\nNo action was taken.")


def test_length_without_calls_is_an_error_with_partial_text():
    loop, provider, _, _, _ = make([_length("Half an ans"), answer("never")])
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.ERROR
    assert run.stop_detail == "the model's answer was incomplete (finish reason length)"
    assert run.final_message == (
        "I stopped before finishing: the model's answer was incomplete "
        "(finish reason length).\nHalf an ans\nWhat happened:\nNo action was taken."
    )
    assert len(run.turns) == 1 and run.turns[0].finish_reason == "length"


def test_incomplete_blank_answer_has_no_partial_text():
    loop, _, _, _, _ = make([_length("  ")])
    run = loop.run("go")
    assert run.final_message == (
        "I stopped before finishing: the model's answer was incomplete "
        "(finish reason length).\nWhat happened:\nNo action was taken."
    )


def test_max_turns_two_lists_both_searches():
    loop, _, _, _, _ = make([calls(SEARCH)], max_turns=2)
    run = loop.run("go")
    assert run.final_message.startswith("I stopped before finishing")
    assert "limit of 2 turns" in run.final_message
    assert run.final_message.count("search_web: done") == 2


def test_every_stop_reason_is_reachable():
    clock = FakeClock(START)
    reached = {
        make([answer("ok")])[0].run("x").stop_reason,
        make([calls(SEARCH)], max_turns=1)[0].run("x").stop_reason,
        make([calls(SEARCH), answer("a")], clock=clock,
             on_turn=lambda t: clock.advance(61), max_seconds=60)[0].run("x").stop_reason,
        make([calls(SEARCH, usage=Usage(900, 200))], max_tokens=1000)[0].run("x").stop_reason,
        make([ProviderError("down")])[0].run("x").stop_reason,
        make([calls(MESSAGE), answer("no")], reply=False)[0].run("x").stop_reason,
    }
    assert reached == set(StopReason)
