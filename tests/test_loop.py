import ast
import logging
import pathlib
from datetime import datetime, timedelta, timezone

import pytest

from iris.gates.approval import ApprovalGate
from iris.harness.gateway import ProviderError
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.now import date_line
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import StopReason
from iris.schemas.tools import RiskLevel, ToolSpec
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


def make(steps, *, reply=True, clock=None, on_turn=None, context=None, registry=None, **limits):
    store = Store()
    registry = registry or build_registry(store)
    ask = Ask(reply)
    provider = ScriptedProvider(steps)
    clock = clock or FakeClock(START)
    controller = TurnController(clock=clock, **limits)
    loop = AgentLoop(
        provider, registry, ApprovalGate(registry, ask), context or ContextManager("You are IRIS."),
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
    assert messages[1]["content"] == f"{date_line(START)}\n\nfind iris and note it"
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
    source = pathlib.Path(__import__("iris.harness.agent", fromlist=["x"]).__file__).read_text()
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


# --- the loop on the context manager

def measures_of(steps, request="go", **kw):
    """Tokens of each request of a run with the default budget."""
    context = ContextManager("You are IRIS.")
    loop, *_ = make(steps, context=context, **kw)
    loop.run(request)
    return [m.tokens for m in context.measures.requests]


def test_every_request_holds_the_date_of_the_clock_in_the_persons_message():
    loop, provider, _, _, _ = make([calls(SEARCH), calls(NOTE), answer("ok")])
    run = loop.run("find iris")
    assert run.started_at == START
    for messages, _tools in provider.requests:
        assert messages[1]["content"] == f"{date_line(run.started_at)}\n\nfind iris"


def test_identity_over_budget_sends_nothing():
    context = ContextManager("x" * 600, ContextPolicy(max_tokens=100))
    loop, provider, _, _, _ = make([answer("never")], context=context)
    run = loop.run("go")
    assert provider.requests == []
    assert run.stop_reason is StopReason.ERROR
    assert run.turns == []
    assert run.stop_detail.startswith("context budget of 100 tokens exceeded: about ")
    assert run.final_message == (
        "I stopped before finishing: the context does not fit its budget.\n"
        "What happened:\nNo action was taken."
    )


def test_second_request_over_budget_keeps_the_first_turn():
    steps = lambda: [calls(NOTE), answer("ok")]  # noqa: E731
    first, second = measures_of(steps())
    assert second > first
    context = ContextManager("You are IRIS.", ContextPolicy(max_tokens=second - 1))
    loop, provider, store, _, _ = make(steps(), context=context)
    before = len(store.list_notes())
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.ERROR
    assert len(run.turns) == 1
    assert len(store.list_notes()) == before + 1
    assert run.stop_detail == f"context budget of {second - 1} tokens exceeded: about {second} needed"
    assert run.final_message == (
        "I stopped before finishing: the context does not fit its budget.\n"
        "What happened:\nsave_note: done"
    )


def test_limits_are_checked_before_the_context_is_built():
    steps = lambda: [calls(NOTE), answer("ok")]  # noqa: E731
    first, second = measures_of(steps())
    assert second > first
    context = ContextManager("You are IRIS.", ContextPolicy(max_tokens=second - 1))
    loop, provider, _, _, _ = make(steps(), context=context, max_turns=1)
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.MAX_TURNS
    assert run.stop_detail == "limit of 1 turns"


LONG_MESSAGE = ("send_message", {"to": "marta", "text": "x" * 20000})


def test_denial_then_final_request_over_budget_stops_denied():
    steps = lambda: [calls(LONG_MESSAGE), answer("not sent")]  # noqa: E731
    first, final = measures_of(steps(), reply=False)
    assert final > first
    context = ContextManager("You are IRIS.", ContextPolicy(max_tokens=final - 1))
    loop, provider, _, _, _ = make(steps(), reply=False, context=context)
    run = loop.run("go")
    assert len(provider.requests) == 1
    assert run.stop_reason is StopReason.DENIED
    assert run.final_message == f"{FIXED}\nWhat happened:\nsend_message: denied"


def test_denial_then_final_budget_error_is_logged(caplog):
    first, final = measures_of([calls(LONG_MESSAGE), answer("x")], reply=False)
    context = ContextManager("You are IRIS.", ContextPolicy(max_tokens=final - 1))
    loop, *_ = make([calls(LONG_MESSAGE), answer("x")], reply=False, context=context)
    with caplog.at_level(logging.WARNING, logger="iris.harness.loop"):
        loop.run("go")
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


BIG = "\n".join(f"line {i} " + "w" * 40 for i in range(300))  # about 5 000 tokens
BIG_CALL = ("big", {})


def big_registry(text=BIG):
    registry = build_registry(Store())
    spec = ToolSpec("big", "Returns a long text.", {"type": "object", "properties": {}}, RiskLevel.READ_ONLY)
    registry.register(spec, lambda: text)
    return registry


def test_large_result_is_archived_and_referenced_in_every_later_request():
    steps = [calls(BIG_CALL)] + [calls(SEARCH)] * 3 + [answer("ok")]
    loop, provider, _, _, _ = make(steps, registry=big_registry())
    run = loop.run("go")
    assert len(provider.requests) == 5
    seen = []
    for messages, _tools in provider.requests[1:]:
        tool = next(m for m in messages if m["role"] == "tool")
        assert tool["content"] != BIG
        assert BIG not in "".join(m["content"] or "" for m in messages)
        seen.append(tool["content"])
    assert len(set(seen)) == 1
    assert seen[0].startswith("[archived result ")
    assert run.turns[0].results[0].content == BIG


def test_archive_holds_one_copy_of_a_large_result():
    archive = ContextArchive()
    context = ContextManager("You are IRIS.", archive=archive)
    steps = [calls(BIG_CALL)] + [calls(SEARCH)] * 3 + [answer("ok")]
    loop, *_ = make(steps, registry=big_registry(), context=context)
    loop.run("go")
    assert len(archive._entries) == 1


def test_large_result_denied_next_turn_is_an_excerpt_in_the_final_request():
    steps = [calls(BIG_CALL), calls(MESSAGE), answer("not sent")]
    loop, provider, _, _, _ = make(steps, reply=False, registry=big_registry())
    run = loop.run("go")
    messages, tools = provider.requests[-1]
    assert tools is None
    assert run.stop_reason is StopReason.DENIED
    joined = "".join(m["content"] or "" for m in messages)
    assert BIG not in joined
    assert "[archived result " in joined


def test_result_under_the_threshold_stays_whole_until_it_is_over():
    text = "\n".join(f"line {i} " + "w" * 40 for i in range(90))  # about 1 500 tokens
    policy = ContextPolicy(max_tool_result_tokens=2000)
    loop, provider, _, _, _ = make(
        [calls(BIG_CALL), answer("ok")], registry=big_registry(text),
        context=ContextManager("You are IRIS.", policy),
    )
    loop.run("go")
    assert next(m for m in provider.requests[1][0] if m["role"] == "tool")["content"] == text
    loop, provider, _, _, _ = make(
        [calls(BIG_CALL), answer("ok")], registry=big_registry(text),
        context=ContextManager("You are IRIS.", ContextPolicy(max_tool_result_tokens=1000)),
    )
    loop.run("go")
    content = next(m for m in provider.requests[1][0] if m["role"] == "tool")["content"]
    assert content.startswith("[archived result ")


def test_loop_builds_no_message_dictionary():
    source = pathlib.Path(__import__("iris.harness.agent", fromlist=["x"]).__file__).read_text()
    assert '"role"' not in source


UNREACHABLE = ProviderError("down")
CUT = LLMResponse("half an ans", [], Usage(10, 5), "length")


@pytest.mark.parametrize(
    ("steps", "reason", "limits"),
    [
        ([calls(SEARCH), answer("All done")], StopReason.COMPLETED, {}),
        ([calls(SEARCH), answer(" ")], StopReason.COMPLETED, {}),
        ([calls(SEARCH), calls(NOTE)], StopReason.MAX_TURNS, {"max_turns": 2}),
        ([UNREACHABLE], StopReason.ERROR, {}),
        ([calls(SEARCH), UNREACHABLE], StopReason.ERROR, {}),
        ([calls(SEARCH), CUT], StopReason.ERROR, {}),
        ([calls(MESSAGE), answer("Not sent")], StopReason.DENIED, {}),
        ([calls(MESSAGE), UNREACHABLE], StopReason.DENIED, {}),
        ([calls(MESSAGE), calls(NOTE)], StopReason.DENIED, {}),
    ],
    ids=["completed", "blank answer", "turn limit", "error without turns", "error after a turn",
         "incomplete answer", "denied, answered", "denied, final request failed",
         "denied, call never handled"],
)
def test_second_run_goes_on_from_the_last_request_of_the_first(steps, reason, limits):
    context = ContextManager("You are IRIS.")
    loop, provider, _, _, _ = make(
        [*steps, answer("second answer")], reply=False, context=context, **limits
    )
    first = loop.run("first")
    assert first.stop_reason is reason and len(provider.requests) == len(steps)
    context.keep(first)
    loop.run("second")
    last, following = provider.requests[len(steps) - 1][0], provider.requests[len(steps)][0]
    assert following[: len(last)] == last
    assert following[-2] == {"role": "assistant", "content": first.final_message}
    assert following[-1]["content"].endswith("second")
    closing = [m for m in following if m["role"] == "assistant" and "tool_calls" not in m]
    assert len(closing) == 1


# --- Restart inside a Run

LONG_NOTE = ("save_note", {"content": "w" * 1500})


def restarting(steps, budget, **limits):
    """A loop whose second Turn takes the Context over the budget, with compaction off."""
    store = Store()
    registry = build_registry(store)
    summaries = []

    def complete(messages):
        summaries.append(messages)
        return LLMResponse("Answer the person.", [], Usage(700, 50), "stop")

    context = ContextManager(
        "You are IRIS.", ContextPolicy(max_tokens=budget, compact_threshold=1),
        complete=complete, risk=registry.risk,
    )
    loop, provider, *_ = make(steps, context=context, registry=registry, **limits)
    return loop, provider, store, context, summaries


def test_run_goes_on_after_a_restart():
    steps = lambda: [calls(LONG_NOTE), calls(LONG_NOTE), answer("All done")]  # noqa: E731
    sizes = measures_of(steps())
    budget = sizes[2] - 1
    assert sizes[1] < budget
    loop, provider, store, context, summaries = restarting(steps(), budget)
    before = len(store.list_notes())
    run = loop.run("note it twice")
    assert run.stop_reason is StopReason.COMPLETED and run.final_message == "All done"
    assert [t.index for t in run.turns] == [1, 2, 3] and run.run_id
    assert len(store.list_notes()) == before + 2
    assert context.measures.restarts == len(summaries) == 1
    assert len(provider.requests) == 3
    last = provider.requests[2][0]
    assert [m["role"] for m in last] == ["system", "user", "user"]
    assert last[1]["content"].count("): done") == 2
    assert all("pinned" not in m for messages, _ in provider.requests for m in messages)


def test_summaries_do_not_count_towards_the_token_limit():
    steps = [calls(LONG_NOTE), calls(LONG_NOTE), calls(SEARCH), answer("ok")]
    loop, _, _, context, _ = restarting(steps, measures_of(steps)[2] - 1, max_tokens=100)
    run = loop.run("go")
    assert run.stop_reason is StopReason.COMPLETED and len(run.turns) == 4
    turns, summaries = run.usage, context.measures.summaries
    assert turns == Usage(40, 20) and summaries == Usage(700, 50)
