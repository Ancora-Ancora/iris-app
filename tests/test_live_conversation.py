import logging
import threading
import time
from datetime import datetime, timedelta
from dataclasses import FrozenInstanceError

import pytest

from iris import live_conversation
from iris.config import ConfigError
from iris.effects import effect_lines
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import ProviderError
from iris.harness.scripted import FakeClock, ScriptedProvider, answer, calls
from iris.harness.tool_turn import DENIED
from iris.harness.turn_controller import TurnController
from iris.live_conversation import (
    Answer,
    Asked,
    Busy,
    Closed,
    Failure,
    Fault,
    Limits,
    LiveConversation,
    NotOpen,
)
from iris.mock_backend.store import Store
from iris.schemas.context import BUDGET_EXCEEDED, ContextPolicy
from iris.schemas.llm import ToolCall
from iris.schemas.run import StopReason
from iris.skills import Skill
from iris.schemas.effect import FileChange, Shown
from iris.tools import KNOWN_TOOLS
from iris.workspace.workspace import Changed, Workspace
from tests.fakes import Answering
from tests.modes import a_mode

WAIT = 5  # seconds: the most a test with real threads waits for an event
LOGGER = "iris.live_conversation"
PAD = " blah" * 60
NOTE = ("save_note", {"content": "Risotto", "tags": []})
MESSAGE = ("send_message", {"to": "Marta", "text": " Arrivo alle 8\n"})
PERSONAL = a_mode("You are IRIS.")
PAUSING = a_mode("You are IRIS.", tools=KNOWN_TOOLS | {"pause"})  # with that of `_with_blocking_tool`
MINUTES = Skill("minutes", "Writes the minutes.", "Date first.", {})
WORK = a_mode(
    "You are IRIS at work.", name="professional", tools=KNOWN_TOOLS - {"send_message"}, skills=(MINUTES,)
)
LUCA = ("send_message", {"to": "luca", "text": "Ciao", "channel": "email"})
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
    """The scripted model; one request arrives, then waits to be let go and gets `late`.

    `hold` picks it, from how many were answered before it and its tools: the second if not given.
    Without `late` it gets the next step.
    """

    def __init__(self, *steps, hold=lambda answered, tools: answered == 1, late=None) -> None:
        super().__init__(steps)
        self.hold, self.late = hold, late
        self.arrived, self.go = threading.Event(), threading.Event()
        self.thread: threading.Thread | None = None

    def complete(self, messages, tools=None):
        if not self.arrived.is_set() and self.hold(len(self.requests), tools):
            self.thread = threading.current_thread()
            self.arrived.set()
            if not self.go.wait(WAIT):
                raise ProviderError("nobody let the model go")
            if self.late is not None:
                self.requests.append((messages, tools))
                if isinstance(self.late, Exception):
                    raise self.late
                return self.late
        return super().complete(messages, tools)


class Threads:
    """Starts each job in a real thread, whose end a test can wait for."""

    def __init__(self) -> None:
        self.started: list[threading.Thread] = []

    def __call__(self, job) -> None:
        self.started.append(threading.Thread(target=job, daemon=True))
        self.started[-1].start()

    def wait(self, position: int = -1) -> None:
        self.started[position].join(WAIT)
        assert not self.started[position].is_alive()


@pytest.fixture
def stores(monkeypatch) -> list[Store]:
    """The Mock store of every Conversation opened, in order."""
    seen = []

    class SeenStore(Store):
        def __init__(self):
            super().__init__()
            seen.append(self)

    monkeypatch.setattr(live_conversation, "Store", SeenStore)
    return seen


def _until(predicate):
    """The first true value of `predicate`, asked again and again for at most WAIT seconds."""
    deadline = time.monotonic() + WAIT
    while not (value := predicate()):
        assert time.monotonic() < deadline, "nothing came of it"
        time.sleep(0.001)
    return value


def answering(provider, *, approve: bool = False, **options) -> LiveConversation:
    """A Conversation whose every Pending call gets `approve` as soon as it is asked."""
    spawn = Answering(approve)
    spawn.live = opened(provider, spawn=spawn, **options)
    return spawn.live


def opened(
    provider, *, mode=PERSONAL, policy=ContextPolicy(), controller=None, **options
) -> LiveConversation:
    options.setdefault("spawn", lambda job: job())
    return LiveConversation(
        provider, mode, policy=policy, controller=controller or TurnController(), **options
    )


def ask(live: LiveConversation, text: str, **options):
    """Ask in the open Conversation; the last exchange of the state after it."""
    live.ask(live.state().id, text, **options)
    return live.state().exchanges[-1]


def last_request(provider: ScriptedProvider) -> list[str]:
    return [m["content"] for m in provider.requests[-1][0]]


def holds(contents: list[str], text: str) -> bool:
    return any(text in content for content in contents)


def requests_until_compaction() -> int:
    """Which padded request is the first to compact the Context under COMPACTING."""
    live = opened(Model(), policy=COMPACTING)
    while not ask(live, PAD).compacted:
        assert len(live.state().exchanges) < 20
    return len(live.state().exchanges)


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
        PERSONAL,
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


def test_a_message_is_not_sent_and_the_state_says_what_it_was(stores):
    live = answering(Model(calls(NOTE, MESSAGE), answer("Not sent.")))
    exchange = ask(live, "Note and message")
    note, message = exchange.turns[0].results
    assert note.error is None and message.error == DENIED
    assert exchange.run.stop_reason is StopReason.DENIED
    number = exchange.asked[0].number
    facts = (("name", "Marta Rossi"), ("channel", "telegram"), ("address", "@marta_rossi"))
    shown = Shown("send_message", facts, "Arrivo alle 8")
    assert exchange.asked == (Asked(number, 1, 1, shown, Answer.NO),)
    (store,) = stores
    assert store.list_messages() == [] and len(store.list_notes()) == 3


def test_only_messages_put_to_the_person_are_asked():
    unknown = ("send_message", {"to": "Nobody", "text": "Ciao"})
    exchange = ask(answering(Model(calls(MESSAGE, unknown, LUCA), answer("No."))), "Write")
    assert [(a.position, to(a)) for a in exchange.asked] == [(0, "Marta Rossi"), (2, "Luca Bianchi")]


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
    position = requests_until_compaction()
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


def test_a_fault_is_logged_when_the_state_already_shows_it():
    live = opened(Model(fault=RuntimeError()))
    seen = []

    class Reader(logging.Handler):
        def emit(self, record):
            seen.append(live.state())

    reader = Reader()
    logging.getLogger(LOGGER).addHandler(reader)
    try:
        ask(live, "Hello")
    finally:
        logging.getLogger(LOGGER).removeHandler(reader)
    assert seen == [live.state()] and not seen[0].working


def test_the_turns_done_before_a_fault_stay_with_what_was_not_sent():
    class FailingAfterFirst(ScriptedProvider):
        def complete(self, messages, tools=None):
            if len(self.requests) == 1:
                raise RuntimeError("secret text")
            return super().complete(messages, tools)

    exchange = ask(answering(FailingAfterFirst([calls(NOTE, MESSAGE)])), "Note and message")
    assert exchange.failure.fault is Fault.UNEXPECTED and exchange.run is None
    assert len(exchange.turns) == 1
    assert [(to(a), a.answer) for a in exchange.asked] == [("Marta Rossi", Answer.NO)]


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


@pytest.mark.parametrize("error", [OSError("secret text"), SystemExit("secret text")])
def test_a_fault_of_on_run_changes_nothing(caplog, error):
    def broken(run, measures):
        raise error

    live = opened(Model(), on_run=broken)
    for text in ("Hello", "Again"):
        exchange = ask(live, text)
        assert exchange.run.final_message == "ok" and exchange.failure is None
    assert type(error).__name__ in caplog.text and "secret text" not in caplog.text


# a new Conversation


def test_the_late_answer_to_an_abandoned_run_does_nothing(stores, caplog):
    provider = WaitingModel(answer("New."), hold=lambda answered, tools: True, late=calls(NOTE))
    spawn, kept = Threads(), []
    live = opened(provider, spawn=spawn, on_run=lambda run, measures: kept.append(run))
    old = live.state()
    try:
        live.ask(old.id, "Save the recipe")
        assert provider.arrived.wait(WAIT)
        live.restart(old.id)
        empty = live.state()
        assert empty.id != old.id and not empty.working and empty.exchanges == ()
        assert empty.limits == old.limits
        live.ask(empty.id, "Hello")
        spawn.wait()
        after = live.state()
        assert not after.working and after.exchanges[0].run.final_message == "New."
    finally:
        provider.go.set()
    spawn.wait(0)
    assert live.state() is after and kept == [after.exchanges[0].run]
    assert len(provider.requests) == 2  # the new one and the late one, then no more
    assert [store.snapshot() for store in stores] == [Store().snapshot()] * 2
    assert caplog.records == []


@pytest.mark.parametrize("late", [answer("Summary."), answer(""), ProviderError("late")])
def test_a_run_abandoned_while_it_waits_for_a_summary_warns_nobody(caplog, late):
    position = requests_until_compaction()
    provider = WaitingModel(answer("ok"), hold=lambda answered, tools: tools is None, late=late)
    spawn = Threads()
    live = opened(provider, policy=COMPACTING, spawn=spawn)
    old = live.state().id
    try:
        for _ in range(position - 1):
            live.ask(old, PAD)
            spawn.wait()
        live.ask(old, PAD)
        assert provider.arrived.wait(WAIT)
        live.restart(old)
        live.ask(live.state().id, "Hello")
        spawn.wait()
        after, sent = live.state(), len(provider.requests)
        assert after.exchanges[0].run is not None
    finally:
        provider.go.set()
    spawn.wait(position - 1)
    assert live.state() is after and len(provider.requests) == sent + 1
    assert caplog.records == []


def test_the_id_left_behind_by_a_new_conversation_is_refused():
    provider = Model()
    live = opened(provider)
    old = live.state().id
    live.restart(old)
    state = live.state()
    with pytest.raises(Closed):
        live.ask(old, "Hello")
    with pytest.raises(Closed):
        live.restart(old)
    assert live.state() is state and provider.requests == []


def test_of_many_threads_with_the_same_id_one_opens_a_new_conversation(stores):
    live = opened(Model())
    old, together, outcomes = live.state().id, threading.Barrier(8), []

    def restart():
        together.wait(WAIT)
        try:
            live.restart(old)
            outcomes.append("opened")
        except Closed:
            outcomes.append("closed")

    spawn = Threads()
    for _ in range(8):
        spawn(restart)
    for position in range(8):
        spawn.wait(position)
    assert sorted(outcomes) == ["closed"] * 7 + ["opened"]
    assert len(stores) == 2


def test_a_new_conversation_knows_nothing_of_the_one_before(stores):
    provider = Model(calls(NOTE), answer("Saved."), calls(NOTE), answer("Saved again."))
    live = opened(provider)
    ask(live, "First text", protected=True)
    live.restart(live.state().id)
    exchange = ask(live, "Second text")
    assert live.state().exchanges == (exchange,)
    request = last_request(provider)
    assert holds(request, "Second text")
    assert not holds(request, "First text") and "Saved." not in request
    first, second = (store.list_notes()[-1] for store in stores)
    assert first.content == "Risotto" and first.id == second.id


# the end


def test_close_gives_the_store_at_the_start_and_now():
    live = opened(Model(calls(NOTE), answer("Saved.")))
    ask(live, "Save the recipe")
    state = live.state()
    effects = live.close()
    (line,) = effect_lines(*effects)
    assert line.startswith("note ") and line.endswith(": Risotto")
    assert live.close() == effects
    for refused in (lambda: live.ask(state.id, "Hello"), lambda: live.restart(state.id)):
        with pytest.raises(Closed):
            refused()
    assert live.state() is state


def test_close_tells_only_the_effects_of_the_open_conversation():
    live = opened(Model(calls(NOTE), answer("Saved.")))
    ask(live, "Save the recipe")
    live.restart(live.state().id)
    assert effect_lines(*live.close()) == []


def test_close_does_not_wait_for_the_run(stores, caplog):
    provider = WaitingModel(calls(NOTE), late=calls(NOTE))
    spawn, kept = Threads(), []
    live = opened(provider, spawn=spawn, on_run=lambda run, measures: kept.append(run))
    try:
        live.ask(live.state().id, "Save the recipe")
        assert provider.arrived.wait(WAIT)
        before = live.state()
        effects = live.close()
        assert spawn.started[0].is_alive() and len(effect_lines(*effects)) == 1
        with pytest.raises(Closed):  # and not Busy
            live.ask(before.id, "Hello")
    finally:
        provider.go.set()
    spawn.wait()
    assert live.state() is before and kept == [] and len(provider.requests) == 2
    assert live.close() == effects and effects[1] == stores[0].snapshot()
    assert caplog.records == []


# abandoned when the model has already answered


def restart(live: LiveConversation) -> None:
    live.restart(live.state().id)


def close(live: LiveConversation) -> None:
    live.close()


@pytest.mark.parametrize("abandon", [restart, close])
def test_a_run_abandoned_during_a_tool_changes_nothing_more(monkeypatch, abandon):
    states = []

    class AbandoningStore(Store):
        def add_note(self, content, tags):
            abandon(live)
            states.append(live.state())
            return super().add_note(content, tags)

    monkeypatch.setattr(live_conversation, "Store", AbandoningStore)
    provider, kept = Model(calls(NOTE), answer("Saved.")), []
    live = opened(provider, on_run=lambda run, measures: kept.append(run))
    live.ask(live.state().id, "Save the recipe")
    assert states == [live.state()] and kept == [] and len(provider.requests) == 1


@pytest.mark.parametrize("abandon", [restart, close])
@pytest.mark.parametrize("error", [None, RuntimeError("secret text")])
def test_a_run_abandoned_at_its_very_end_changes_nothing_more(monkeypatch, caplog, abandon, error):
    states = []

    def keep(self, run, *, protected=False):
        abandon(live)
        states.append(live.state())
        if error is not None:
            raise error

    monkeypatch.setattr(ContextManager, "keep", keep)
    kept = []
    live = opened(Model(), on_run=lambda run, measures: kept.append(run))
    live.ask(live.state().id, "Hello")
    assert states == [live.state()] and kept == [] and caplog.records == []


@pytest.mark.parametrize("abandon", [restart, close])
def test_a_run_abandoned_during_a_tool_builds_no_other_context(monkeypatch, caplog, abandon):
    """The next one would be too large even to be summarised, and the manager would warn of it."""
    abandoned = []

    class AbandoningStore(Store):
        def add_note(self, content, tags):
            if not abandoned:
                abandoned.append(live.state().id)
                abandon(live)
            return super().add_note(content, tags)

    monkeypatch.setattr(live_conversation, "Store", AbandoningStore)
    long = ("save_note", {"content": "blah " * 900})
    provider = Model(calls(long, long, long), answer("Saved."))
    policy = ContextPolicy(max_tokens=1500, keep_recent=0)
    live = opened(provider, policy=policy)
    live.ask(live.state().id, "Save them")
    assert abandoned and len(provider.requests) == 1
    assert caplog.records == []


def _with_blocking_tool(monkeypatch):
    """A test tool `pause` that signals it ran and then waits to be let go."""
    from iris.schemas.tools import RiskLevel, ToolSpec

    reached, go = threading.Event(), threading.Event()
    real = live_conversation.build_registry

    def build(*known):
        registry = real(*known)

        def pause() -> str:
            reached.set()
            go.wait(WAIT)
            return "paused"

        spec = ToolSpec("pause", "Wait.", {"type": "object", "properties": {}}, RiskLevel.READ_ONLY)
        registry.register(spec, pause)
        return registry

    monkeypatch.setattr(live_conversation, "build_registry", build)
    return reached, go


def test_a_step_shows_before_its_turn_ends(monkeypatch):
    reached, go = _with_blocking_tool(monkeypatch)
    ended = threading.Event()
    live = LiveConversation(
        Model(calls(NOTE, ("pause", {})), answer("Done.")),
        PAUSING,
        policy=ContextPolicy(),
        controller=TurnController(),
        on_run=lambda run, measures: ended.set(),
    )
    try:
        live.ask(live.state().id, "Note, then wait")
        assert reached.wait(WAIT)
        (exchange,) = live.state().exchanges
        assert exchange.turns == ()
        assert [(o.call.name, o.status) for o in exchange.current] == [("save_note", "done")]
    finally:
        go.set()
    assert ended.wait(WAIT)
    (exchange,) = live.state().exchanges
    assert exchange.current == ()
    assert [c.name for c in exchange.turns[0].proposed_calls] == ["save_note", "pause"]


def test_watched_has_every_public_method_of_the_registry():
    from iris.tools.registry import ToolRegistry

    public = lambda cls: {n for n in dir(cls) if not n.startswith("_")}  # noqa: E731
    assert public(ToolRegistry) <= public(live_conversation._Watched)


def test_a_refused_call_is_recorded_at_once(monkeypatch):
    reached, go = _with_blocking_tool(monkeypatch)
    ended = threading.Event()
    live = LiveConversation(
        Model(calls(("save_note", {"content": 5}), ("pause", {})), answer("Done.")),
        PAUSING,
        policy=ContextPolicy(),
        controller=TurnController(),
        on_run=lambda run, measures: ended.set(),
    )
    try:
        live.ask(live.state().id, "Bad note, then wait")
        assert reached.wait(WAIT)
        (exchange,) = live.state().exchanges
        assert [(o.call.name, o.status) for o in exchange.current] == [("save_note", "failed")]
    finally:
        go.set()
    assert ended.wait(WAIT)


# the Pending call


def started(provider, request="Write to Marta", **options):
    """A Conversation with real threads whose request is under way; its threads."""
    spawn = Threads()
    live = opened(provider, spawn=spawn, **options)
    live.ask(live.state().id, request)
    return live, spawn


def pending(live: LiveConversation) -> Asked:
    return _until(lambda: live.state().pending)


def to(asked: Asked) -> str:
    """The recipient of a question on a message."""
    return dict(asked.shown.facts)["name"]


def outbox(live: LiveConversation) -> list:
    return live.close()[1]["messages"]


def test_a_yes_in_the_page_sends_one_message():
    live, spawn = started(Model(calls(("send_message", {"to": "marta", "text": "Arrivo alle 8"})), answer("Sent.")))
    asked = pending(live)
    assert asked.shown.action == "send_message" and asked.shown.text == "Arrivo alle 8"
    assert asked.shown.facts == (("name", "Marta Rossi"), ("channel", "telegram"), ("address", "@marta_rossi"))
    assert (asked.turn, asked.position, asked.answer) == (1, 0, Answer.WAITING)
    assert live.state().working
    live.decide(live.state().id, asked.number, approve=True)
    assert live.state().exchanges[0].asked[0].answer is Answer.YES and live.state().pending is None
    spawn.wait()
    (exchange,) = live.state().exchanges
    assert exchange.run.stop_reason is StopReason.COMPLETED
    assert exchange.turns[0].results[0].error is None
    (message,) = outbox(live)
    assert message["name"] == "Marta Rossi" and message["text"] == "Arrivo alle 8"


def test_a_no_in_the_page_denies():
    live, spawn = started(Model(calls(MESSAGE), answer("Not sent.")))
    asked = pending(live)
    live.decide(live.state().id, asked.number, approve=False)
    assert live.state().exchanges[0].asked[0].answer is Answer.NO
    spawn.wait()
    (exchange,) = live.state().exchanges
    assert exchange.turns[0].results[0].error == DENIED
    assert exchange.asked[0].answer is Answer.NO
    assert outbox(live) == []


def test_a_denial_shows_as_a_step_at_once(monkeypatch):
    reached, go = _with_blocking_tool(monkeypatch)
    live, spawn = started(Model(calls(MESSAGE, ("pause", {})), answer("Not sent.")), mode=PAUSING)
    try:
        asked = pending(live)
        live.decide(live.state().id, asked.number, approve=False)
        assert reached.wait(WAIT)
        (exchange,) = live.state().exchanges
        assert [(o.call.name, o.status) for o in exchange.current] == [("send_message", "denied")]
    finally:
        go.set()
    spawn.wait()


def test_the_first_answer_wins():
    live, spawn = started(Model(calls(MESSAGE), answer("Not sent.")))
    asked = pending(live)
    live.decide(live.state().id, asked.number, approve=False)
    with pytest.raises(NotOpen):
        live.decide(live.state().id, asked.number, approve=True)
    spawn.wait()
    assert live.state().exchanges[0].asked[0].answer is Answer.NO
    assert outbox(live) == []


def test_only_the_number_waiting_can_be_answered():
    live, spawn = started(Model(calls(MESSAGE), answer("Not sent.")))
    asked = pending(live)
    state = live.state()
    for number in (asked.number + 1, asked.number - 1, 0):
        with pytest.raises(NotOpen):
            live.decide(state.id, number, approve=True)
    with pytest.raises(Closed):
        live.decide("another", asked.number, approve=True)
    assert live.state() is state
    live.decide(state.id, asked.number, approve=False)
    spawn.wait()


def test_only_a_true_approve_is_a_yes():
    live, spawn = started(Model(calls(MESSAGE), answer("Not sent.")))
    asked = pending(live)
    live.decide(live.state().id, asked.number, approve="yes")
    spawn.wait()
    assert live.state().exchanges[0].asked[0].answer is Answer.NO
    assert outbox(live) == []


def test_a_yes_after_a_new_conversation_is_refused(stores):
    provider = Model(calls(MESSAGE), answer("Sent."))
    live, spawn = started(provider)
    old = live.state().id
    asked = pending(live)
    live.restart(old)
    new = live.state()
    assert new.pending is None and not new.working
    with pytest.raises(Closed):
        live.decide(old, asked.number, approve=True)
    with pytest.raises(NotOpen):
        live.decide(new.id, asked.number, approve=True)
    spawn.wait()
    assert len(provider.requests) == 1
    assert [store.list_messages() for store in stores] == [[], []]
    assert live.state() is new


def test_close_wakes_a_pending_call_with_a_denial(stores):
    provider = Model(calls(MESSAGE), answer("Sent."))
    live, spawn = started(provider)
    asked = pending(live)
    before = live.state()
    effects = live.close()
    assert effects[1]["messages"] == []
    with pytest.raises(Closed):
        live.decide(before.id, asked.number, approve=True)
    spawn.wait()
    assert len(provider.requests) == 1
    assert stores[0].list_messages() == [] and live.state() is before


def test_two_critical_calls_are_asked_one_at_a_time():
    live, spawn = started(Model(calls(MESSAGE, LUCA), answer("One sent.")))
    first = pending(live)
    assert to(first) == "Marta Rossi" and len(live.state().exchanges[0].asked) == 1
    live.decide(live.state().id, first.number, approve=True)
    second = _until(lambda: (p := live.state().pending) and p.number != first.number and p)
    assert (to(second), second.position, second.number) == ("Luca Bianchi", 1, first.number + 1)
    (done,) = live.state().exchanges[0].current
    assert done.call.name == "send_message" and done.status == "done"
    live.decide(live.state().id, second.number, approve=False)
    spawn.wait()
    (exchange,) = live.state().exchanges
    assert [(to(a), a.answer) for a in exchange.asked] == [
        ("Marta Rossi", Answer.YES),
        ("Luca Bianchi", Answer.NO),
    ]
    assert [m["name"] for m in outbox(live)] == ["Marta Rossi"]


def test_a_pending_call_waits_across_reads():
    provider = Model(calls(MESSAGE), answer("Not sent."))
    live, spawn = started(provider)
    asked = pending(live)
    for _ in range(100):
        assert live.state().pending == asked
    assert len(provider.requests) == 1
    live.decide(live.state().id, asked.number, approve=False)
    spawn.wait()
    assert outbox(live) == []


def test_a_critical_call_of_any_action_waits_for_the_person(monkeypatch):
    from iris.schemas.effect import Effect
    from iris.schemas.tools import RiskLevel, ToolSpec

    ran = []

    class Wipe:
        def resolve(self):
            return Effect(lambda: ran.append("wipe") or "wiped", Shown("wipe"))

    reached, go = _with_blocking_tool(monkeypatch)
    paused = live_conversation.build_registry

    def build(*known):
        registry = paused(*known)
        registry.register(ToolSpec("wipe", "Wipes.", {"type": "object"}, RiskLevel.CRITICAL), Wipe())
        return registry

    monkeypatch.setattr(live_conversation, "build_registry", build)
    mode = a_mode("You are IRIS.", tools=KNOWN_TOOLS | {"pause", "wipe"})
    live, spawn = started(Model(calls(("wipe", {}), ("pause", {})), answer("Not done.")), mode=mode)
    try:
        asked = pending(live)
        assert asked.shown == Shown("wipe")
        live.decide(live.state().id, asked.number, approve=False)
        assert reached.wait(WAIT)
        (exchange,) = live.state().exchanges
        assert [(o.call.name, o.status) for o in exchange.current] == [("wipe", "denied")]
    finally:
        go.set()
    spawn.wait()
    assert ran == []


def test_a_denial_given_before_asking_is_shown_as_a_step():
    refused, asked = [], []
    registry = live_conversation.build_registry(Store())
    gate = live_conversation._PageGate(registry, lambda c, e: asked.append(c) or True, refused.append)
    never_checked = ToolCall("c1", "send_message", '{"to": "marta", "text": "x"}')
    assert gate.request(never_checked) is False
    assert refused == [never_checked] and asked == []


def test_a_refused_call_before_a_critical_one():
    live, spawn = started(Model(calls(("save_note", {"content": 5}), MESSAGE), answer("No.")))
    asked = pending(live)
    assert asked.position == 1
    (refused,) = live.state().exchanges[0].current
    assert refused.status == "failed"
    live.decide(live.state().id, asked.number, approve=False)
    spawn.wait()


def test_numbers_never_repeat_across_conversations():
    live = answering(Model(calls(MESSAGE), answer("No."), calls(MESSAGE), answer("No.")))
    first = ask(live, "Write").asked[0].number
    live.restart(live.state().id)
    assert ask(live, "Write").asked[0].number == first + 1


@pytest.mark.parametrize("abandon", [restart, close])
def test_nothing_runs_after_a_pending_call_is_abandoned(stores, abandon):
    provider = Model(calls(MESSAGE, NOTE), answer("Done."))
    live, spawn = started(provider)
    pending(live)
    abandon(live)
    spawn.wait()
    assert len(provider.requests) == 1
    seeded = len(Store().list_notes())
    for store in stores:
        assert len(store.list_notes()) == seeded and store.list_messages() == []
        assert "Risotto" not in repr(store.snapshot())
    assert "save_note" not in repr(live.state())


def test_a_yes_racing_a_restart_never_sends(stores):
    for _ in range(50):
        stores.clear()
        live, spawn = started(Model(calls(MESSAGE), answer("Sent.")))
        old = live.state().id
        asked = pending(live)
        together, refused = threading.Barrier(2), []

        def approve():
            together.wait(WAIT)
            try:
                live.decide(old, asked.number, approve=True)
            except Closed:
                refused.append(True)

        def restart_():
            together.wait(WAIT)
            live.restart(old)

        racers = [threading.Thread(target=approve), threading.Thread(target=restart_)]
        for racer in racers:
            racer.start()
        for racer in racers:
            racer.join(WAIT)
        spawn.wait()
        old_store, new_store = stores
        assert new_store.list_messages() == [] and live.state().pending is None
        if refused:  # the new Conversation came first: the yes never reached the Pending call
            assert old_store.list_messages() == []
        # else the yes came first: the message may have gone before the restart, a true effect


def test_the_wait_does_not_count_towards_the_time_limit():
    clock = FakeClock(datetime(2026, 12, 18, 9, 0, 0))
    provider = Model(calls(MESSAGE), answer("Sent."))
    live, spawn = started(provider, controller=TurnController(max_seconds=60, clock=clock))
    asked = pending(live)
    clock.advance(300)  # five minutes of the person thinking it over
    live.decide(live.state().id, asked.number, approve=True)
    spawn.wait()
    (exchange,) = live.state().exchanges
    assert exchange.run.stop_reason is StopReason.COMPLETED
    assert len(outbox(live)) == 1
    assert exchange.run.ended_at == clock()  # the record keeps the wall-clock times
    assert exchange.run.ended_at - exchange.run.started_at == timedelta(minutes=5)


def test_an_answer_given_at_once_does_not_count_towards_the_time_limit():
    """The wait starts when the message is shown, however late the Run gets to go on after that."""
    answered = threading.Event()

    class HeldClock(FakeClock):
        def __call__(self):
            if live.state().pending is not None:  # shown: held until the person has answered
                assert answered.wait(WAIT)
            return super().__call__()

    clock = HeldClock(datetime(2026, 12, 18, 9, 0, 0))
    provider, spawn = Model(calls(MESSAGE), answer("Sent.")), Threads()
    live = opened(provider, spawn=spawn, controller=TurnController(max_seconds=60, clock=clock))
    live.ask(live.state().id, "Write to Marta")  # after `live` is set: the Run reads the clock
    asked = pending(live)
    clock.advance(300)
    live.decide(live.state().id, asked.number, approve=True)
    answered.set()
    spawn.wait()
    (exchange,) = live.state().exchanges
    assert exchange.run.stop_reason is StopReason.COMPLETED


def test_a_yes_and_a_restart_while_the_run_wakes_never_send(stores, monkeypatch):
    woke, release = threading.Event(), threading.Event()

    class HeldPending(live_conversation._Pending):
        def __init__(self, number):
            super().__init__(number)
            decided = self.decided
            wait = decided.wait

            def held(timeout=None):
                result = wait(timeout)
                woke.set()  # the Run has woken but has not yet taken the lock
                assert release.wait(WAIT)
                return result

            decided.wait = held

    monkeypatch.setattr(live_conversation, "_Pending", HeldPending)
    provider = Model(calls(MESSAGE), answer("Sent."))
    live, spawn = started(provider)
    old = live.state().id
    asked = pending(live)
    live.decide(old, asked.number, approve=True)
    assert woke.wait(WAIT)
    live.restart(old)
    release.set()
    spawn.wait()
    assert stores[0].list_messages() == []
    assert len(provider.requests) == 1


# Created documents

PDF = ("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": "riepilogo"})


def test_the_documents_created_outlive_their_conversation(tmp_path):
    workspace = Workspace(tmp_path / "files", "anna")
    live = opened(Model(calls(PDF), answer("Fatto.")), workspace=workspace)
    ask(live, "Prepara il riepilogo")
    live.restart(live.state().id)
    assert live.files() == (FileChange("created", workspace.folder / "riepilogo.pdf"),)


def test_without_a_workspace_nothing_is_created():
    live = opened(Model(calls(PDF), answer("Non posso.")))
    exchange = ask(live, "Prepara il riepilogo")
    assert "unknown tool crea_documento" in exchange.turns[0].results[0].error
    assert live.files() == ()


# the change of Mode


def change(live: LiveConversation, mode=WORK) -> None:
    live.change_mode(live.state().id, mode)


def system_text(provider: ScriptedProvider) -> str:
    return provider.requests[-1][0][0]["content"]


def offered(provider: ScriptedProvider) -> set[str]:
    return {tool["name"] for tool in provider.requests[-1][1]}


def test_the_same_conversation_goes_on_in_another_mode():
    provider = Model(answer("Noted."), answer("Tea."))
    live = opened(provider)
    ask(live, "My favourite drink is tea")
    before = live.state()
    assert live.mode() is PERSONAL and "send_message" in offered(provider)
    change(live)
    assert live.mode() is WORK and live.state() == before
    ask(live, "What do I like to drink?")
    request = last_request(provider)
    assert system_text(provider) == WORK.prompt and not holds(request, PERSONAL.prompt)
    assert holds(request, "My favourite drink is tea") and "Noted." in request
    assert "load_skill" in offered(provider) and "send_message" not in offered(provider)
    assert [e.mode for e in live.state().exchanges] == ["personal", "professional"]


def test_a_skill_of_the_new_mode_is_loaded_as_a_step():
    live = opened(Model(answer("ok"), calls(("load_skill", {"name": "minutes"})), answer("Done.")))
    ask(live, "Hello")
    change(live)
    assert ask(live, "Write the minutes").turns[0].results[0].content == "Date first."


def test_a_message_sent_before_the_change_stays_protected():
    provider = Model(calls(MESSAGE), answer("ok"))
    live = answering(provider, approve=True, policy=COMPACTING)
    ask(live, "Write to Marta")
    change(live, a_mode("AT WORK", name="professional", tools={"save_note"}))
    while not ask(live, f"Fact:{PAD}").compacted:
        assert len(live.state().exchanges) < 40
    assert offered(provider) == {"save_note", "read_archive"}
    messages = provider.requests[-1][0]
    assert not holds(last_request(provider), "Write to Marta")  # that far back, but for the message
    assert [c.name for m in messages for c in m.get("tool_calls") or []] == ["send_message"]


def refuses(live: LiveConversation, error: type[Exception], conversation: str | None = None) -> None:
    before, mode = live.state(), live.mode()
    with pytest.raises(error):
        live.change_mode(conversation or before.id, WORK)
    assert live.state() is before and live.mode() is mode


def test_no_change_of_mode_while_iris_works():
    provider = WaitingModel(answer("ok"), hold=lambda answered, tools: answered == 0)
    live, spawn = started(provider)
    try:
        assert provider.arrived.wait(WAIT)
        refuses(live, Busy)
    finally:
        provider.go.set()
    spawn.wait()
    assert system_text(provider) == PERSONAL.prompt
    change(live)
    assert live.mode() is WORK


def test_no_change_of_mode_while_a_call_waits():
    live, spawn = started(Model(calls(MESSAGE), answer("Sent.")))
    asked = pending(live)
    refuses(live, Busy)
    live.decide(live.state().id, asked.number, approve=True)
    spawn.wait()
    change(live)
    assert len(outbox(live)) == 1


def test_no_change_of_mode_of_another_conversation_or_after_the_end():
    live = opened(Model())
    old = live.state().id
    live.restart(old)
    refuses(live, Closed, old)
    live.close()
    refuses(live, Closed)


def test_a_closed_conversation_is_told_before_its_run():
    provider = WaitingModel(answer("ok"), hold=lambda answered, tools: True)
    live, spawn = started(provider)
    try:
        assert provider.arrived.wait(WAIT)
        live.close()
        refuses(live, Closed)
    finally:
        provider.go.set()
    spawn.wait()


@pytest.mark.parametrize("error", [ProviderError("down"), ConfigError("no sign-in"), RuntimeError("x")])
def test_a_change_of_mode_after_a_run_that_failed(error):
    provider = Model(answer("Noted."), answer("ok"))
    live = opened(provider)
    ask(live, "First text")
    provider.fault = error
    ask(live, "Second text")
    before = live.state()
    change(live)
    assert live.state() == before and not before.working
    third = ask(live, "Third text")
    assert third.run.final_message == "ok" and third.mode == "professional"
    request = last_request(provider)
    assert system_text(provider) == WORK.prompt and holds(request, "First text")
    assert holds(request, "Second text") is isinstance(error, ProviderError)  # its Run ended, and is kept


def test_a_change_of_mode_after_a_thread_that_could_not_start():
    def broken(job):
        raise RuntimeError("can't start new thread")

    live = opened(Model(), spawn=broken)
    ask(live, "Hello")
    change(live)
    assert live.mode() is WORK


def test_a_new_conversation_is_in_the_mode_in_use():
    provider = Model()
    live = opened(provider)
    change(live)
    live.restart(live.state().id)
    assert live.mode() is WORK
    assert ask(live, "Hello").mode == "professional" and system_text(provider) == WORK.prompt


def test_the_mode_in_use_can_be_chosen_again():
    provider = Model()
    live = opened(provider)
    again = a_mode("Edited meanwhile.")
    change(live, again)
    ask(live, "Hello")
    assert live.mode() is again and system_text(provider) == "Edited meanwhile."


def test_a_change_while_a_request_reads_its_files():
    """The request is opened after it: all of it is in the new Mode."""

    class ChangingFiles:
        image = None

        def content(self, request, names):
            change(live)
            return request

    provider = Model()
    live = opened(provider, files=ChangingFiles())
    exchange = ask(live, "Look", attachments=["a.png"])
    assert exchange.mode == "professional" and system_text(provider) == WORK.prompt
    assert "load_skill" in offered(provider) and "send_message" not in offered(provider)


def test_a_change_after_a_run_was_abandoned_does_not_reach_it():
    provider = WaitingModel(answer("New."), hold=lambda answered, tools: True, late=calls(NOTE))
    live, spawn = started(provider)
    try:
        assert provider.arrived.wait(WAIT)
        live.restart(live.state().id)
        change(live)
        live.ask(live.state().id, "Hello")
        spawn.wait()
        after = live.state()
    finally:
        provider.go.set()
    spawn.wait(0)
    assert live.state() is after and [e.mode for e in after.exchanges] == ["professional"]
    assert [r[0][0]["content"] for r in provider.requests] == [WORK.prompt, PERSONAL.prompt]


# A file to replace or delete waits as a message does

REPLACE = ("write_file", {"path": "appunti.md", "content": "nuovo"})
DELETE = ("delete_file", {"path": "appunti.md"})


@pytest.fixture
def notes(tmp_path):
    """A Workspace with one file of the person."""
    workspace = Workspace(tmp_path / "files", "anna")
    workspace.create("appunti.md", b"vecchio")
    return workspace


def approved(live):
    live.decide(live.state().id, pending(live).number, approve=True)


def denied(live):
    live.decide(live.state().id, pending(live).number, approve=False)


@pytest.mark.parametrize("asked_for, action, text", [(REPLACE, "replace_file", "nuovo"), (DELETE, "delete_file", None)])
def test_a_file_waits_with_what_the_gate_shows(notes, tmp_path, asked_for, action, text):
    live, spawn = started(Model(calls(asked_for), answer("Done.")), "Change it", workspace=notes)
    asked = pending(live)
    assert (asked.shown.action, asked.shown.text, asked.answer) == (action, text, Answer.WAITING)
    assert dict(asked.shown.facts)["path"] == "appunti.md"
    assert str(tmp_path) not in repr(live.state()) and (notes.folder / "appunti.md").read_bytes() == b"vecchio"
    denied(live)
    spawn.wait()
    (exchange,) = live.state().exchanges
    assert exchange.turns[0].results[0].error == DENIED and exchange.asked[0].answer is Answer.NO
    assert (notes.folder / "appunti.md").read_bytes() == b"vecchio" and live.files() == ()


@pytest.mark.parametrize("asked_for, left", [(REPLACE, b"nuovo"), (DELETE, None)])
def test_a_yes_in_the_page_changes_the_file(notes, asked_for, left):
    live, spawn = started(Model(calls(asked_for), answer("Done.")), "Change it", workspace=notes)
    approved(live)
    spawn.wait()
    result = live.state().exchanges[0].turns[0].results[0]
    assert result.error is None and result.approved
    file = notes.folder / "appunti.md"
    assert (file.read_bytes() if file.exists() else None) == left


@pytest.mark.parametrize("abandon", [restart, close])
@pytest.mark.parametrize("asked_for", [REPLACE, DELETE])
def test_an_abandoned_question_leaves_the_file(notes, asked_for, abandon):
    live, spawn = started(Model(calls(asked_for), answer("Done.")), "Change it", workspace=notes)
    pending(live)
    abandon(live)
    spawn.wait()
    assert (notes.folder / "appunti.md").read_bytes() == b"vecchio" and live.files() == ()


@pytest.mark.parametrize("asked_for", [REPLACE, DELETE])
def test_a_file_changed_while_it_waits_is_left_alone(notes, asked_for):
    live, spawn = started(Model(calls(asked_for), answer("Done.")), "Change it", workspace=notes)
    pending(live)
    (notes.folder / "appunti.md").write_bytes(b"di un altro programma")
    approved(live)
    spawn.wait()
    assert str(Changed()) in live.state().exchanges[0].turns[0].results[0].error
    assert (notes.folder / "appunti.md").read_bytes() == b"di un altro programma"
