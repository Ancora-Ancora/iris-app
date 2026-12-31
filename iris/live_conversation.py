"""One live Conversation held by a server: each request is pursued by a Run in its own thread.

Who shows it reads `state()`, an immutable value replaced whole under a lock, as often as needed.
Nothing here knows how the state is shown or in which language.
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
import traceback
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any

from iris.config import ConfigError
from iris.accounts import Accounts
from iris.exchange import Answer, Asked, Exchange, Failure, Fault, Limits, read_exchanges
from iris.files import Files, NotAttachable
from iris.gates.approval import ApprovalGate
from iris.harness.budget import Meter
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import DatabaseError
from iris.harness.gateway import LLMProvider
from iris.harness.images import open_image
from iris.harness.loop import AgentLoop
from iris.harness.multimodal import Readings
from iris.harness.problems import one_line
from iris.harness.state_manager import Changed, Checkpoint, Saved
from iris.harness.tool_turn import DENIED, Outcome
from iris.harness.turn_controller import Stop, TurnController
from iris.kept import Kept, checkpoint
from iris.mock_backend.sqlite_store import SqliteStore
from iris.mock_backend.store import Store
from iris.modes import Mode
from iris.rag.documents import Documents, Indexed
from iris.real.web_search import Tool
from iris.runtime.telemetry import RecordedRun
from iris.schemas.context import ContextMeasures, ContextPolicy
from iris.schemas.domain import Message, Note, Reminder
from iris.schemas.effect import Effect, FileChange
from iris.schemas.llm import LLMResponse, ToolCall
from iris.schemas.memory import MemoryEntry, UserProfile
from iris.schemas.media import Content, ExtractMode, text_of
from iris.schemas.run import AgentRun, Turn
from iris.schemas.text import is_blank, writable
from iris.schemas.tools import RiskLevel, ToolResult, ToolSpec
from iris.tools import build_registry, read_document, send_message
from iris.tools.registry import Tool as RegisteredTool, ToolRegistry
from iris.workspace.workspace import Workspace

_LATEST = 50  # Memories and Runs shown
_WRITERS = ("save_note", "set_reminder", "send_message")  # of what `Earlier` lists
_log = logging.getLogger(__name__)


class Busy(Exception):
    """A Run of the open Conversation is in progress."""


class Closed(Exception):
    """The id is not the one of the open Conversation, or no Conversation is open any more."""


class NotSaved(Exception):
    """No Conversation is saved with that id."""


class Unsaved(Exception):
    """The open Conversation could not be saved, and what was asked needs it saved."""


class NotOpen(Exception):
    """The number is not the one of the Pending call of the open Conversation."""


class _Abandoned(BaseException):
    """Ends a Run whose Conversation is no longer open.

    Not an `Exception`: the context manager would take it for a failed summary and go on.
    """


@dataclass(frozen=True)
class Earlier:
    """What was already kept when the Conversation started, the initial content of the store left out."""

    notes: tuple[Note, ...] = ()
    reminders: tuple[Reminder, ...] = ()
    messages: tuple[Message, ...] = ()


@dataclass(frozen=True)
class Known:
    """What IRIS knows of the person now; None when it cannot be read."""

    profile: UserProfile | None
    memories: tuple[MemoryEntry, ...] = ()
    saved: tuple[Saved, ...] = ()  # Conversations, the latest saved first
    runs: tuple[RecordedRun, ...] = ()  # of every command, the last ended first
    week: dict | None = None  # `Telemetry.summary` of the last seven days
    runs_readable: bool = True
    indexed: Indexed = Indexed()  # the documents IRIS may search


@dataclass(frozen=True)
class ConversationState:
    id: str
    working: bool
    limits: Limits
    exchanges: tuple[Exchange, ...]
    earlier: Earlier = Earlier()
    unsaved: bool = False  # a finished Run is not saved
    kept: bool = False  # it can be found again among the saved ones

    @property
    def pending(self) -> Asked | None:
        """The message waiting for the person's decision, if any."""
        if not self.exchanges:
            return None
        waiting = (a for a in self.exchanges[-1].asked if a.answer is Answer.WAITING)
        return next(waiting, None)


class _AbandonableProvider(LLMProvider):
    """The Provider as one Conversation sees it, until that Conversation is abandoned."""

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self.abandoned = False

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict] | None = None
    ) -> LLMResponse:
        self._check()
        try:
            return self._provider.complete(messages, tools)
        finally:  # in place of an error too: nobody is to be warned of a summary that failed late
            self._check()

    def _check(self) -> None:
        if self.abandoned:
            raise _Abandoned


class _Watched:
    """The registry of one Conversation, telling what each call came to as soon as it is known."""

    def __init__(
        self,
        registry: ToolRegistry,
        record: Callable[[Outcome], None],
        abandoned: Callable[[], bool],
    ) -> None:
        self._registry = registry
        self._record = record
        self._abandoned = abandoned

    def register(self, spec: ToolSpec, fn: RegisteredTool) -> None:
        self._registry.register(spec, fn)

    def specs(self) -> list[ToolSpec]:
        return self._registry.specs()

    def only(self, names: Iterable[str]) -> _Watched:
        """As that of the registry, and still watched."""
        return _Watched(self._registry.only(names), self._record, self._abandoned)

    def risk(self, name: str) -> RiskLevel | None:
        return self._registry.risk(name)

    def check(self, call: ToolCall) -> ToolResult | None:
        refusal = self._registry.check(call)
        if refusal is not None:
            self._record(Outcome(call, refusal))
        return refusal

    def effect(self, call: ToolCall) -> Effect | None:
        return self._registry.effect(call)

    def grant(self, call: ToolCall) -> None:
        self._registry.grant(call)

    def execute(self, call: ToolCall) -> ToolResult:
        if self._abandoned():  # a call after a denied one: no effect on an abandoned Conversation
            raise _Abandoned
        result = self._registry.execute(call)
        self._record(Outcome(call, result))
        return result


class _Pending:
    """The wait of one Pending call: woken by the person's answer, or by a denial."""

    def __init__(self, number: int) -> None:
        self.number = number
        self.answer = Answer.WAITING
        self.decided = threading.Event()


class _PausingController(TurnController):
    """The limits of a Conversation's Runs, with the time spent waiting for the person left out.

    `waited` is that time for the Run in progress; the Run record keeps its wall-clock times.
    """

    def __init__(self, shared: TurnController) -> None:
        super().__init__(shared.max_turns, shared.max_seconds, shared.max_tokens, shared.clock)
        self.waited = timedelta(0)

    def check_budget(self, run: AgentRun) -> Stop | None:
        return super().check_budget(replace(run, started_at=run.started_at + self.waited))


class _PageGate(ApprovalGate):
    """The gate of a Conversation held for the page: each critical call waits for the person."""

    def __init__(
        self,
        registry: ToolRegistry,
        ask_and_wait: Callable[[ToolCall, Effect], bool],
        refused: Callable[[ToolCall], None],
    ) -> None:
        super().__init__(registry, ask=lambda description: False)  # never asked: see `ask_about`
        self._ask_and_wait = ask_and_wait
        self._refused = refused
        self._put = False

    def request(self, call: ToolCall) -> bool:
        self._put = False
        approved = super().request(call)
        if not approved and not self._put:  # denied before the page was asked: a step all the same
            self._refused(call)
        return approved

    def ask_about(self, call: ToolCall, effect: Effect) -> bool:
        """True only for a yes given in the page to this call; it never raises `_Abandoned`."""
        self._put = True
        return self._ask_and_wait(call, effect)


def _denial(call: ToolCall) -> Outcome:
    return Outcome(call, ToolResult(call.id, "", DENIED))


def _earlier(store: SqliteStore, exchanges: tuple[Exchange, ...]) -> Earlier:
    """What the store holds but for its initial content and what the exchanges themselves wrote."""
    left_out = {item["id"] for items in Store().snapshot().values() for item in items}
    left_out |= {
        written
        for exchange in exchanges
        for turn in exchange.turns
        for call, result in zip(turn.proposed_calls, turn.results)
        if call.name in _WRITERS and result.error is None and (written := _written_id(result.content))
    }

    def added(items: list) -> tuple:
        return tuple(item for item in items if item.id not in left_out)

    return Earlier(added(store.list_notes()), added(store.list_reminders()), added(store.list_messages()))


def _written_id(content: str) -> str | None:
    try:
        data = json.loads(content)
        return str(data.get("sent", data)["id"])  # a message is told under `sent`
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


class _Conversation:
    """Everything that belongs to one Conversation, so that it can be replaced whole."""

    def __init__(
        self,
        provider: LLMProvider,
        mode: Mode,
        policy: ContextPolicy,
        shared: TurnController,
        on_turn: Callable[[_Conversation, Turn], None],
        on_step: Callable[[_Conversation, Outcome], None],
        ask_and_wait: Callable[[_Conversation, ToolCall], bool],
        kept: Kept | None,
        model: str,
        found: Checkpoint | None = None,
        exchanges: tuple[Exchange, ...] = (),
        documents: Documents | None = None,
        web: Callable[[Meter], Tool] | None = None,
        files: Files | None = None,
        readings: Readings | None = None,
        workspace: Workspace | None = None,
        on_file: Callable[[FileChange], None] | None = None,
        ruled_tables: ExtractMode = ExtractMode.VISUAL,
    ) -> None:
        self.controller = _PausingController(shared)
        self._on_turn, self._on_step, self._ask_and_wait = on_turn, on_step, ask_and_wait
        self._model = model
        self._images = open_image if files is None else files.image
        memory = None if kept is None else kept.memory
        self.store = Store() if kept is None else kept.store
        self.snapshot = self.store.snapshot if kept is None else kept.snapshot
        self.at_start = self.snapshot()
        self.provider = _AbandonableProvider(provider)
        self.meter = Meter(self.provider, model)
        archive = ContextArchive(policy.max_tool_result_tokens) if found is None else found.archive
        self.archive = archive
        self.title = None if found is None else found.title
        self.saved_at = None if found is None else found.state.updated_at
        self._whole = build_registry(  # every Tool: each Mode takes its own from here
            self.store,
            archive,
            memory,
            None if documents is None else documents.now().retriever,
            web and web(self.meter),
            files and read_document.make(files, self.meter, model, readings, ruled_tables),
            workspace,
            on_file,
        )
        self.context = ContextManager(
            mode.prompt,
            policy,
            archive,
            complete=self.meter.complete,
            risk=lambda name: self._worn.risk(name),  # of the Mode worn when it asks
            profile=None if memory is None else memory.profile_text,
        )
        self.wear(mode)
        if found is not None:
            self.context.resume(found.state.messages, [e.run for e in exchanges if e.run is not None])
        # The measures at the last Run kept: those of a Run not kept are dropped by the next one.
        self.last_measures = self.context.measures
        limits = Limits(shared.max_turns, shared.max_seconds, shared.max_tokens)
        earlier = Earlier() if kept is None else _earlier(kept.store, exchanges)
        name = str(uuid.uuid4()) if found is None else found.state.session_id
        self.state = ConversationState(name, False, limits, exchanges, earlier, kept=found is not None)
        self.pending: _Pending | None = None  # the open one, while its Run waits for it

    def wear(self, mode: Mode) -> None:
        """Go on in `mode` from the next request; `RuntimeError`, and nothing changes, during one."""
        self.context.change_system(mode.prompt)  # first: it is what may refuse
        self.mode = mode
        self._worn = _Watched(
            mode.equip(self._whole),
            lambda outcome: self._on_step(self, outcome),
            lambda: self.provider.abandoned,
        )
        self.loop = AgentLoop(
            self.provider,
            self._worn,
            _PageGate(
                self._worn,
                lambda call, effect: self._ask_and_wait(self, call, effect),
                lambda call: self._on_step(self, _denial(call)),
            ),
            self.context,
            controller=self.controller,
            on_turn=lambda turn: self._on_turn(self, turn),
            model=self._model,
            images=self._images,
        )

    def abandon(self) -> None:
        """Called with the lock held: nothing more of this Conversation reaches its state."""
        self.provider.abandoned = True
        if self.pending is not None:
            # Overwrites a yes already given, on purpose: the waking path refuses it anyway, for `abandoned`.
            self.pending.answer = Answer.NO
            self.pending.decided.set()


def _start_thread(job: Callable[[], None]) -> None:
    threading.Thread(target=job, name="iris-run", daemon=True).start()


def _log_fault(what: str, error: BaseException) -> None:
    """One error record with the type and where it was raised, never the text of the error."""
    frames = "".join(
        f'\n  File "{frame.filename}", line {frame.lineno}, in {frame.name}'
        for frame in traceback.extract_tb(error.__traceback__)
    )
    _log.error("%s: %s%s", what, type(error).__name__, frames)


class LiveConversation:
    """The open Conversation; every method may be called from any thread.

    At most one Run of it is in progress. After `restart` or `close` nothing the Run left behind
    does reaches the state, and it sends no further request.

    It goes on in `mode`, and so do the ones after it, until `change_mode`.

    Each Conversation has its own Mock store, or shares what is `kept` with the others. With a
    `workspace` IRIS can read and write its files and create documents; `files` lists what it did to them.

    Each critical call of a Run waits, as the state's `pending`, for `decide`; `restart` and
    `close` wake it with a denial.

    `on_run` is called in the thread of each Run kept, after the state shows it. The next Run may
    start as soon as the state shows the end of one, so two calls may overlap. `spawn` runs a job,
    in a daemon thread unless told otherwise.
    """

    def __init__(
        self,
        provider: LLMProvider,
        mode: Mode,
        *,
        policy: ContextPolicy,
        controller: TurnController,
        kept: Kept | None = None,
        accounts: Accounts | None = None,
        documents: Documents | None = None,
        web: Callable[[Meter], Tool] | None = None,
        files: Files | None = None,
        readings: Readings | None = None,
        workspace: Workspace | None = None,
        on_run: Callable[[AgentRun, ContextMeasures], None] | None = None,
        spawn: Callable[[Callable[[], None]], None] = _start_thread,
        ruled_tables: ExtractMode = ExtractMode.VISUAL,
    ) -> None:
        self._on_run = on_run
        self._spawn = spawn
        self._lock = threading.Lock()  # held to read or replace a state, never during a Run
        # One new Conversation, or change of Mode, at a time; taken before `_saving`.
        self._restarting = threading.Lock()
        self._saving = threading.Lock()  # held to save, and to replace the open one; taken before `_lock`
        self._numbers = itertools.count(1)  # of the Pending calls, taken with the lock held
        self._kept = kept
        self._accounts = accounts
        self._documents = documents
        self._files = files
        self._written: list[FileChange] = []  # by every Conversation: the files outlive each one
        self._max_read_tokens = policy.max_tool_result_tokens
        self._new = lambda mode, found=None, exchanges=(): _Conversation(
            provider,
            mode,
            policy,
            controller,
            self._add_turn,
            self._add_step,
            self._ask_and_wait,
            kept,
            "" if accounts is None else accounts.model,
            found,
            exchanges,
            documents,
            web,
            files,
            readings,
            workspace,
            self._add_file,
            ruled_tables,
        )
        self._open = self._new(mode)
        self._at_start = None if kept is None else self._open.at_start  # what is kept outlives each one
        self._effects: tuple[dict, dict] | None = None  # set once closed
        self._memory = None if kept is None else kept.memory

    def state(self) -> ConversationState:
        with self._lock:
            return self._open.state

    def mode(self) -> Mode:
        """The one in use: that of the next request."""
        with self._lock:
            return self._open.mode

    def change_mode(self, conversation: str, mode: Mode) -> None:
        """Go on in another Mode from the next request, and keep the choice for the Owner.

        Raises `Closed`, `Busy`, `Unsaved`, or `DatabaseError` when the choice cannot be kept:
        nothing changes then.
        """
        # `_restarting`: a Conversation being opened was made in the Mode in use, and would bring it back.
        # `_saving`: a save going on ends first, and tells whether the Conversation is saved.
        with self._restarting, self._saving, self._lock:
            self._check_open(conversation)
            if self._open.state.working:
                raise Busy
            if self._kept is not None:
                if self._open.state.unsaved:
                    raise Unsaved
                self._kept.choices.choose(mode.name)
            self._open.wear(mode)

    def files(self) -> tuple[FileChange, ...]:
        """Each file written or deleted, as it was done, in every Conversation."""
        with self._lock:
            return tuple(self._written)

    def _add_file(self, change: FileChange) -> None:
        with self._lock:
            self._written.append(change)

    def known(self) -> Known:
        """What IRIS knows of the person and their documents, read now."""
        known = self._remembered()
        return known if self._documents is None else replace(known, indexed=self._documents.now())

    def _remembered(self) -> Known:
        """What IRIS knows of the person, read now: another program may have changed it."""
        if self._memory is None:
            return Known(UserProfile(user_id="nobody"))
        try:
            profile = self._memory.get_profile(self._memory.user_id)
            saved = tuple(self._kept.states.saved())
            known = Known(profile, tuple(self._memory.latest(_LATEST)), saved)
        except DatabaseError as error:
            _log.debug("the memory could not be read: %s", type(error).__name__)
            known = Known(None)
        try:  # apart: what is wrong with a Run hides nothing else
            runs = tuple(self._kept.runs.latest(_LATEST))
            return replace(known, runs=runs, week=self._kept.runs.summary(timedelta(days=7)))
        except DatabaseError as error:
            _log.debug("the runs could not be read: %s", type(error).__name__)
            return replace(known, runs_readable=False)

    def trace(self, run_id: str) -> AgentRun:
        """A recorded Run, whole; `LookupError` when there is none, or `DatabaseError`."""
        if self._kept is None:
            raise LookupError("no run")
        recorded, run = self._kept.runs.trace(run_id)
        if recorded.run_id != run_id:
            raise LookupError("no run")
        return run

    def ask(
        self, conversation: str, text: str, *, protected: bool = False, attachments: Sequence[str] = ()
    ) -> None:
        """Open an exchange for the request and return at once; its Run goes on by itself.

        `attachments` are names given by `Files.attach`. Raises `Closed`, `Busy`, `ValueError` for a
        blank text or `NotAttachable`: nothing changes then.
        """
        request, names = writable(text).strip(), tuple(dict.fromkeys(attachments))
        with self._lock:  # refused before any file is read
            self._check_ready(conversation, request)
        content = self._content(request, names)  # it reads the files: not with the lock held
        with self._lock:
            self._check_ready(conversation, request)
            current = self._open
            state = current.state
            exchange = Exchange(request, protected, limits=state.limits, attachments=names, mode=current.mode.name)
            exchanges = (*state.exchanges, exchange)
            current.state = replace(state, working=True, exchanges=exchanges)
        try:
            self._spawn(lambda: self._pursue(current, content, protected))
        except Exception as error:  # e.g. no more threads: IRIS must not stay at work for ever
            self._fail(current, error)

    def _check_ready(self, conversation: str, request: str) -> None:
        """Called with the lock held."""
        self._check_open(conversation)
        if self._open.state.working:
            raise Busy
        if is_blank(request):
            raise ValueError("the request is blank")

    def _content(self, request: str, names: tuple[str, ...]) -> Content:
        if not names:
            return request
        if self._files is None:
            raise NotAttachable("no file can be attached here", "missing")
        return self._files.content(request, names)

    def restart(self, conversation: str, saved: str | None = None) -> None:
        """Open a new Conversation or a saved one, abandoning the Run in progress.

        Raises `Closed` for another id, `NotSaved`, or `DatabaseError`: nothing changes then.
        """
        with self._restarting:
            with self._lock:
                self._check_open(conversation)
            if saved == conversation:
                return
            # It may read a file: not with the lock of the state held. `_restarting` keeps the Mode still.
            new = self._new(self._open.mode) if saved is None else self._saved(saved)
            # A save going on ends first: later it would replace what is saved after it.
            with self._saving, self._lock:
                self._check_open(conversation)
                self._open.abandon()
                self._open = new

    def _saved(self, session_id: str) -> _Conversation:
        found = None if self._kept is None else self._kept.states.read(session_id, self._max_read_tokens)
        if found is None:
            raise NotSaved
        # Numbered again: those of the program that saved them may be taken here.
        exchanges = tuple(
            replace(e, asked=tuple(replace(a, number=next(self._numbers)) for a in e.asked))
            for e in read_exchanges(found.record)
        )
        return self._new(self._open.mode, found, exchanges)

    def _save(self, conversation: _Conversation, last: Exchange) -> str | None:
        """Save the Conversation, its last exchange ended, with `_saving` held; the id it is saved with.

        None when it is not saved. When another program changed what was saved, both are kept: this
        one goes on as a new Conversation.
        """
        if self._kept is None:
            return None
        exchanges = [*conversation.state.exchanges[:-1], last]
        try:
            now = checkpoint(
                conversation.state.id, conversation.context, conversation.archive, conversation.title, exchanges
            )
            try:
                at = self._kept.states.write(now, conversation.saved_at)
            except Changed:
                _log.warning("the saved conversation was changed by another program: saved as a new one")
                now = replace(now, state=replace(now.state, session_id=str(uuid.uuid4())))
                at = self._kept.states.write(now)
        except Exception as error:  # the answer is shown all the same, and that it is not saved
            _log.warning("the conversation could not be saved: %s", type(error).__name__)
            return None
        conversation.title, conversation.saved_at = now.title, at
        return now.state.session_id

    def _record(self, conversation: _Conversation, run: AgentRun, request: str) -> None:
        """Before the page shows the end of the Run, which it then finds among the others."""
        if self._accounts is None:
            return
        if self._accounts.record(run, request, conversation.meter.budget) is not None:
            _log.warning("a run could not be recorded")

    def close(self) -> tuple[dict, dict]:
        """Abandon the Run in progress and refuse any later action.

        Returns the store of the open Conversation at its start and now; what is kept, at the start
        of the first one and now. Again, the same.
        """
        with self._lock:
            if self._effects is None:
                self._open.abandon()
                self._effects = (self._at_start or self._open.at_start, self._open.snapshot())
            return self._effects

    def decide(self, conversation: str, number: int, *, approve: bool) -> None:
        """Answer the Pending call with that number; the state shows the answer on return.

        Only `approve=True` is a yes. Raises `Closed`, or `NotOpen` for a number not waiting;
        nothing changes then.
        """
        with self._lock:
            self._check_open(conversation)
            current = self._open
            pending = current.pending
            waiting = pending is not None and pending.answer is Answer.WAITING
            if not waiting or pending.number != number:
                raise NotOpen
            pending.answer = Answer.YES if approve is True else Answer.NO
            exchange = current.state.exchanges[-1]
            asked = tuple(
                replace(a, answer=pending.answer) if a.number == number else a
                for a in exchange.asked
            )
            self._replace_last(current, working=True, asked=asked)
            pending.decided.set()

    def _check_open(self, conversation: str) -> None:
        """Called with the lock held."""
        if self._effects is not None or conversation != self._open.state.id:
            raise Closed

    def _pursue(self, conversation: _Conversation, content: Content, protected: bool) -> None:
        conversation.controller.waited = timedelta(0)
        try:
            if self._accounts is not None:
                conversation.loop.budget = conversation.meter.budget = self._accounts.budget()
            run = conversation.loop.run(content)
            conversation.context.keep(run, protected=protected)
        except _Abandoned:
            return
        except BaseException as error:  # nobody else would see it: not even SystemExit is let go
            self._fail(conversation, error)
            return
        # Read before the exchange ends: from then on another Run may be changing them.
        measures = conversation.context.measures
        reduced = self._reduced(conversation)
        conversation.last_measures = measures
        ended = {"turns": tuple(run.turns), "run": run, **reduced}
        with self._saving:
            self._record(conversation, run, text_of(content))  # paid for, also when abandoned at its very end
            if conversation.provider.abandoned:
                return
            saved = self._save(conversation, replace(conversation.state.exchanges[-1], **ended))
            shown = self._update(conversation, working=False, saved=saved, **ended)
        if not shown or self._on_run is None:
            return
        try:
            self._on_run(run, measures)
        except BaseException as error:  # SystemExit too: in a thread it would end in silence
            _log_fault("on_run callback failed", error)

    def _add_turn(self, conversation: _Conversation, turn: Turn) -> None:
        exchange = conversation.state.exchanges[-1]  # only the thread of its Run changes it
        shown = self._update(
            conversation,
            working=True,
            turns=(*exchange.turns, turn),
            current=(),
            **self._reduced(conversation),
        )
        if not shown:  # here, before the loop builds another Context and the manager warns of it
            raise _Abandoned

    def _add_step(self, conversation: _Conversation, outcome: Outcome) -> None:
        exchange = conversation.state.exchanges[-1]  # only the thread of its Run changes it
        self._update(
            conversation, working=True, current=(*exchange.current, outcome)
        )  # abandoned: nothing, the Run stops at the provider

    def _ask_and_wait(self, conversation: _Conversation, call: ToolCall, effect: Effect) -> bool:
        """Ask the person about a critical call and wait for the answer; any doubt is a no.

        Called in the thread of the Run, by its gate; the wait does not hold the lock.
        """
        denial = _denial(call)
        try:
            shown = effect.shown
            if shown.action != send_message.SPEC.name or shown.text is None:
                raise ValueError("no words for this call")
            facts = dict(shown.facts)
            name, channel, address = facts["name"], facts["channel"], facts["address"]
        except Exception as error:  # what the page cannot say is not approved
            _log.warning("the page cannot show a call, call denied: %s", type(error).__name__)
            self._add_step(conversation, denial)
            return False
        # Read before the call is shown: the answer can come as soon as it is.
        waiting_since = conversation.controller.clock()
        with self._lock:
            if conversation.provider.abandoned:
                return False  # nothing reaches the state of an abandoned Conversation
            pending = _Pending(next(self._numbers))
            exchange = conversation.state.exchanges[-1]
            asked = Asked(
                pending.number,
                len(exchange.turns) + 1,
                len(exchange.current),
                name,
                channel,
                address,
                shown.text,
                Answer.WAITING,
            )
            conversation.pending = pending
            self._replace_last(conversation, working=True, asked=(*exchange.asked, asked))
        pending.decided.wait()
        conversation.controller.waited += conversation.controller.clock() - waiting_since
        with self._lock:
            conversation.pending = None
            if pending.answer is Answer.YES and not conversation.provider.abandoned:
                return True  # `decide` showed the yes; `_Watched` records what the call does
        self._add_step(conversation, denial)
        return False

    def _fail(self, conversation: _Conversation, error: BaseException) -> None:
        """End the exchange without a Run: the Context will never hold its request."""
        if isinstance(error, ConfigError):
            failure = Failure(Fault.ACCESS, one_line(str(error)))
        else:
            failure = Failure(Fault.UNEXPECTED, type(error).__name__)
        # While IRIS is still at work, so nobody else uses the Context: a change of Mode needs it closed.
        conversation.context.drop()
        shown = self._update(
            conversation, working=False, failure=failure, compacted=False, restarted=False
        )
        if shown and failure.fault is Fault.UNEXPECTED:
            _log_fault("a request failed", error)

    @staticmethod
    def _reduced(conversation: _Conversation) -> dict[str, bool]:
        """Whether the Context was compacted or restarted since the request was opened."""
        now, before = conversation.context.measures, conversation.last_measures
        return {
            "compacted": now.compactions > before.compactions,
            "restarted": now.restarts > before.restarts,
        }

    def _update(
        self, conversation: _Conversation, *, working: bool, saved: str | None = "", **changes: object
    ) -> bool:
        """Replace the state with one whose last exchange has the changes.

        False, and nothing changes, when the Conversation was abandoned.
        """
        with self._lock:
            if conversation.provider.abandoned:
                return False
            self._replace_last(conversation, working=working, **changes)
            if saved is None:
                conversation.state = replace(conversation.state, unsaved=True)
            elif saved:
                conversation.state = replace(conversation.state, id=saved, unsaved=False, kept=True)
            return True

    @staticmethod
    def _replace_last(conversation: _Conversation, *, working: bool, **changes: object) -> None:
        """Called with the lock held, for a Conversation not abandoned."""
        state = conversation.state
        *earlier, last = state.exchanges
        exchanges = (*earlier, replace(last, **changes))
        conversation.state = replace(state, working=working, exchanges=exchanges)
