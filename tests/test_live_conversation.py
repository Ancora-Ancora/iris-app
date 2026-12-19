import logging
import threading
from dataclasses import FrozenInstanceError

import pytest

from iris import live_conversation
from iris.config import ConfigError
from iris.harness.gateway import ProviderError
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.tool_turn import DENIED
from iris.harness.turn_controller import TurnController
from iris.live_conversation import (
    Busy,
    Closed,
    Failure,
    Fault,
    Limits,
    LiveConversation,
    Unsent,
)
from iris.mock_backend.store import Store
from iris.schemas.context import BUDGET_EXCEEDED, ContextPolicy
from iris.schemas.run import StopReason

WAIT = 5  # seconds: the most a test with real threads waits for an event
LOGGER = "iris.live_conversation"
PAD = " blah" * 60
NOTE = ("save_note", {"content": "Risotto", "tags": []})
MESSAGE = ("send_message", {"to": "Marta", "text": " Arrivo alle 8\n"})
# Small enough for a compaction within a few padded requests.
COMPACTING = ContextPolicy(max_tokens=2000, keep_recent=2, max_tool_result_tokens=500)
# No compaction: above the budget only a Restart helps.
RESTARTING = ContextPolicy(max_tokens=2000, compact_threshold=1, max_tool_result_tokens=500)


class Model(ScriptedProvider):
    """The scripted model; `fault` is raised once, at the next request of a Run."""

    def __init__(self, *steps, fault: BaseException | None = None) -> None:
        super().__init__(steps or [answer("ok")])
        self.fault = fault

    def complete(self, messages, tools=None):
        fault = self.fault
        if fault is not None and tools is not None:
            self.fault = None
            raise fault
        return super().complete(messages, tools)

    @property
    def summaries(self) -> int:
        return sum(tools is None for _, tools in self.requests)


class WaitingModel(ScriptedProvider):
    """The scripted model; its second request arrives, then waits to be let go."""

    def __init__(self, *steps) -> None:
        super().__init__(steps)
        self.arrived, self.go = threading.Event(), threading.Event()
        self.thread: threading.Thread | None = None

    def complete(self, messages, tools=None):
        if len(self.requests) == 1:
            self.thread = threading.current_thread()
            self.arrived.set()
            if not self.go.wait(WAIT):
                raise ProviderError("nobody let the model go")
        return super().complete(messages, tools)


def opened(provider, *, policy=ContextPolicy(), controller=None, **options) -> LiveConversation:
    options.setdefault("spawn", lambda job: job())
    return LiveConversation(
        provider, "You are IRIS.", policy=policy, controller=controller or TurnController(), **options
    )


def ask(live: LiveConversation, text: str, **options):
    """Ask in the open Conversation; the last exchange of the state after it."""
    live.ask(live.state().id, text, **options)
    return live.state().exchanges[-1]


def last_request(provider: ScriptedProvider) -> list[str]:
    return [m["content"] for m in provider.requests[-1][0]]


def holds(contents: list[str], text: str) -> bool:
    return any(text in content for content in contents)


# the state


def test_a_new_conversation_is_empty_and_tells_its_limits():
    live = opened(Model(), controller=TurnController(3, 60, 900))
    state = live.state()
    assert state.id and not state.working and state.exchanges == ()
    assert state.limits == Limits(turns=3, seconds=60, tokens=900)
    assert live.state() is state
    assert opened(Model()).state().id != state.id
    with pytest.raises(FrozenInstanceError):
        state.working = True


def test_a_later_request_builds_on_the_earlier_ones():
    provider = Model(answer("Noted."), answer("Tea."))
    live = opened(provider)
    first = ask(live, "My favourite drink is tea")
    second = ask(live, "What do I like to drink?")
    assert live.state().exchanges == (first, second)
    assert first.ended and second.ended and not live.state().working
    assert first.run.final_message == "Noted." and second.run.final_message == "Tea."
    assert second.turns == tuple(second.run.turns) and len(second.turns) == 1
    request = last_request(provider)
    assert holds(request, "My favourite drink is tea") and "Noted." in request


def test_a_run_stopped_by_a_limit_stays_in_the_conversation():
    provider = Model(calls(NOTE), answer("Go on."))
    live = opened(provider, controller=TurnController(max_turns=1))
    stopped = ask(live, "Save the recipe")
    assert stopped.run.stop_reason is StopReason.MAX_TURNS
    ask(live, "And then?")
    assert stopped.run.final_message in last_request(provider)


# the text of a request


@pytest.mark.parametrize(
    "text, sent",
    [
        ("/exit", "/exit"),
        ("!tea", "!tea"),
        ("one\ntwo 👩‍🍳\nthree", "one\ntwo 👩‍🍳\nthree"),
        ("  tea \n", "tea"),
        ("a\ud800", "a\ufffd"),
    ],
)
def test_the_text_reaches_the_model_whole(text, sent):
    provider = Model()
    exchange = ask(opened(provider), text)
    assert exchange.request == sent
    assert last_request(provider)[-1].endswith(f"\n\n{sent}")


def test_a_request_too_long_for_the_budget_ends_and_the_next_one_too():
    policy = ContextPolicy(max_tokens=20_000)
    live = opened(Model(), policy=policy)
    long = ask(live, "x" * 200_000)
    assert long.run.stop_reason is StopReason.ERROR
    assert long.run.stop_detail.startswith(BUDGET_EXCEEDED)
    assert ask(live, "Hello").run.final_message == "ok"


@pytest.mark.parametrize("text", ["", " \n\t", "\u200b"])
def test_a_blank_request_changes_nothing(text):
    provider = Model()
    live = opened(provider)
    ask(live, "Hello")
    before = live.state()
    with pytest.raises(ValueError):
        live.ask(before.id, text)
    assert live.state() is before and len(provider.requests) == 1


def test_the_id_of_another_conversation_is_refused_before_anything_else():
    provider = Model()
    live = opened(provider)
    before = live.state()
    for text in ("Hello", ""):
        with pytest.raises(Closed):
            live.ask("another", text)
    assert live.state() is before and provider.requests == []


# a Run in its own thread


def test_the_state_shows_the_run_while_it_goes_on_in_its_thread():
    provider = WaitingModel(calls(NOTE), answer("Saved."))
    ended = threading.Event()
    live = LiveConversation(
        provider,
        "You are IRIS.",
        policy=ContextPolicy(),
        controller=TurnController(),
        on_run=lambda run, measures: ended.set(),
    )
    conversation = live.state().id
    try:
        live.ask(conversation, "Save the recipe")
        assert provider.arrived.wait(WAIT)
        during = live.state()
        assert during.working
        (exchange,) = during.exchanges
        assert not exchange.ended and exchange.run is None
        assert [c.name for t in exchange.turns for c in t.proposed_calls] == ["save_note"]
        for text in ("Another", ""):
            with pytest.raises(Busy):
                live.ask(conversation, text)
        with pytest.raises(Closed):
            live.ask("another", "Another")
        assert live.state() is during
        assert provider.thread is not threading.current_thread() and provider.thread.daemon
    finally:
        provider.go.set()
    assert ended.wait(WAIT)
    after = live.state()
    assert not after.working and after.exchanges[0].run.final_message == "Saved."
    assert len(during.exchanges[0].turns) == 1  # a state already read does not change


def test_a_thread_that_cannot_start_does_not_leave_iris_at_work():
    jobs = []

    def spawn(job):
        if not jobs:
            jobs.append(job)
            raise RuntimeError("can't start new thread")
        job()

    live = opened(Model(), spawn=spawn)
    exchange = ask(live, "Hello")
    assert exchange.failure == Failure(Fault.UNEXPECTED, "RuntimeError")
    assert not live.state().working
    assert ask(live, "Hello again").run is not None


# calls denied


def test_a_message_is_not_sent_and_the_state_says_what_it_was(monkeypatch):
    stores = []

    class SeenStore(Store):
        def __init__(self):
            super().__init__()
            stores.append(self)

    monkeypatch.setattr(live_conversation, "Store", SeenStore)
    exchange = ask(opened(Model(calls(NOTE, MESSAGE), answer("Not sent."))), "Note and message")
    note, message = exchange.turns[0].results
    assert note.error is None and message.error == DENIED
    assert exchange.run.stop_reason is StopReason.DENIED
    assert exchange.unsent == (
        Unsent(1, 1, "Marta Rossi", "telegram", "@marta_rossi", "Arrivo alle 8"),
    )
    (store,) = stores
    assert store.list_messages() == [] and len(store.list_notes()) == 3


def test_only_denied_messages_are_unsent():
    luca = ("send_message", {"to": "luca", "text": "Ciao", "channel": "email"})
    unknown = ("send_message", {"to": "Nobody", "text": "Ciao"})
    exchange = ask(opened(Model(calls(MESSAGE, unknown, luca), answer("No."))), "Write")
    assert [(u.position, u.name) for u in exchange.unsent] == [(0, "Marta Rossi"), (2, "Luca Bianchi")]


# protected content, compactions and Restarts


def test_a_protected_message_outlives_the_compaction_that_one_exchange_tells():
    provider = Model()
    live = opened(provider, policy=COMPACTING)
    rule = "Always answer in   three words"
    assert ask(live, rule, protected=True).protected
    expected = [False]
    while True not in expected[:-1] and len(expected) < 20:
        before = provider.summaries
        exchange = ask(live, f"Fact {len(expected)}:{PAD}")
        expected.append(provider.summaries > before)
        assert not exchange.protected
    assert [e.compacted for e in live.state().exchanges] == expected
    assert expected.count(True) == 1 and expected[-1] is False
    assert not any(e.restarted for e in live.state().exchanges)
    request = last_request(provider)
    assert holds(request, rule) and not holds(request, "Fact 1:")


def test_the_exchange_that_caused_a_restart_tells_it():
    live = opened(Model(), policy=RESTARTING)
    while not ask(live, PAD).restarted:
        assert len(live.state().exchanges) < 20
    assert not ask(live, "Hello").restarted
    assert [e.restarted for e in live.state().exchanges].count(True) == 1
    assert not any(e.compacted for e in live.state().exchanges)


def test_a_compaction_lost_with_a_fault_is_told_by_the_exchange_that_does_it_again():
    def padded_until_compaction(live):
        while not ask(live, PAD).compacted:
            assert len(live.state().exchanges) < 20
        return len(live.state().exchanges)

    position = padded_until_compaction(opened(Model(), policy=COMPACTING))
    provider = Model()
    live = opened(provider, policy=COMPACTING)
    for _ in range(position - 1):
        ask(live, PAD)
    assert provider.summaries == 0
    provider.fault = RuntimeError("secret text")
    failed = ask(live, PAD)
    assert provider.summaries == 1 and failed.failure and not failed.compacted
    assert ask(live, PAD).compacted


# faults


def test_no_access_to_the_model_ends_the_exchange_and_not_the_conversation(caplog):
    provider = Model(fault=ConfigError("no\nsign-in"))
    live = opened(provider)
    first = ask(live, "First text")
    assert first.ended and first.run is None and not live.state().working
    assert first.failure == Failure(Fault.ACCESS, "no sign-in")
    second = ask(live, "Second text")
    assert second.run is not None and second.failure is None
    assert not holds(last_request(provider), "First text")
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("error", [RuntimeError("secret text"), SystemExit("secret text")])
def test_an_unexpected_fault_is_logged_without_its_text(caplog, error):
    provider = Model(fault=error)
    live = opened(provider)
    first = ask(live, "First text")
    assert first.failure == Failure(Fault.UNEXPECTED, type(error).__name__)
    assert not live.state().working
    assert ask(live, "Second text").run is not None
    assert not holds(last_request(provider), "First text")
    (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert record.name == LOGGER
    assert type(error).__name__ in record.getMessage()
    assert "test_live_conversation.py" in record.getMessage()  # the frame that raised
    assert "secret text" not in caplog.text and "First text" not in caplog.text


def test_the_turns_done_before_a_fault_stay_with_what_was_not_sent():
    class FailingAfterFirst(ScriptedProvider):
        def complete(self, messages, tools=None):
            if len(self.requests) == 1:
                raise RuntimeError("secret text")
            return super().complete(messages, tools)

    exchange = ask(opened(FailingAfterFirst([calls(NOTE, MESSAGE)])), "Note and message")
    assert exchange.failure.fault is Fault.UNEXPECTED and exchange.run is None
    assert len(exchange.turns) == 1
    assert [u.name for u in exchange.unsent] == ["Marta Rossi"]


# on_run


def test_on_run_gets_each_run_kept_and_the_measures():
    seen = []
    provider = Model(fault=ConfigError("no sign-in"))
    live = opened(provider, on_run=lambda run, m: seen.append((run, len(m.requests))))
    ask(live, "First")
    runs = [ask(live, "Second").run, ask(live, "Third").run]
    assert seen == [(runs[0], 1), (runs[1], 2)]


def test_on_run_finds_the_exchange_ended():
    states = []
    live = opened(Model(), on_run=lambda run, measures: states.append(live.state()))
    ask(live, "Hello")
    assert states == [live.state()] and not states[0].working


def test_a_fault_of_on_run_changes_nothing(caplog):
    def broken(run, measures):
        raise OSError("secret text")

    live = opened(Model(), on_run=broken)
    for text in ("Hello", "Again"):
        exchange = ask(live, text)
        assert exchange.run.final_message == "ok" and exchange.failure is None
    assert "OSError" in caplog.text and "secret text" not in caplog.text
