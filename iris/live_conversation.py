"""One live Conversation held by a server: each request is pursued by a Run in its own thread.

Who shows it reads `state()`, an immutable value replaced whole under a lock, as often as needed.
Nothing here knows how the state is shown or in which language.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from iris.config import ConfigError
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider
from iris.harness.loop import AgentLoop
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome
from iris.harness.turn_controller import TurnController
from iris.mock_backend.store import Store
from iris.schemas.context import ContextMeasures, ContextPolicy
from iris.schemas.llm import LLMResponse
from iris.schemas.run import AgentRun, Turn
from iris.schemas.llm import ToolCall
from iris.schemas.text import is_blank
from iris.schemas.tools import RiskLevel, ToolResult, ToolSpec
from iris.tools import build_registry, send_message
from iris.tools.registry import ToolRegistry

_SURROGATES = re.compile("[\ud800-\udfff]")
_log = logging.getLogger(__name__)


class Busy(Exception):
    """A Run of the open Conversation is in progress."""


class Closed(Exception):
    """The id is not the one of the open Conversation, or no Conversation is open any more."""


class _Abandoned(BaseException):
    """Ends a Run whose Conversation is no longer open.

    Not an `Exception`: the context manager would take it for a failed summary and go on.
    """


class Fault(StrEnum):
    ACCESS = "access"  # the model cannot be used as configured, e.g. no sign-in
    UNEXPECTED = "unexpected"


@dataclass(frozen=True)
class Failure:
    """Why a request ended without a Run."""

    fault: Fault
    detail: str


@dataclass(frozen=True)
class Unsent:
    """A message that was denied, as the Outbox would have kept it."""

    turn: int
    position: int  # of the call in its Turn, from 0
    name: str
    channel: str
    address: str
    text: str


@dataclass(frozen=True)
class Limits:
    """The limits of each Run; None is no limit."""

    turns: int
    seconds: int | None
    tokens: int | None


@dataclass(frozen=True)
class Exchange:
    """One request and what came of it so far."""

    request: str
    protected: bool = False
    turns: tuple[Turn, ...] = ()
    run: AgentRun | None = None  # None until it ends, and for good after a failure
    failure: Failure | None = None
    compacted: bool = False  # the Context was compacted to pursue this request
    restarted: bool = False
    unsent: tuple[Unsent, ...] = ()
    current: tuple[Outcome, ...] = ()  # the Turn in progress, in call order

    @property
    def ended(self) -> bool:
        return self.run is not None or self.failure is not None


@dataclass(frozen=True)
class ConversationState:
    id: str
    working: bool
    limits: Limits
    exchanges: tuple[Exchange, ...]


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

    def __init__(self, registry: ToolRegistry, record: Callable[[Outcome], None]) -> None:
        self._registry = registry
        self._record = record

    def register(self, spec: ToolSpec, fn: Callable[..., str]) -> None:
        self._registry.register(spec, fn)

    def specs(self) -> list[ToolSpec]:
        return self._registry.specs()

    def risk(self, name: str) -> RiskLevel | None:
        return self._registry.risk(name)

    def check(self, call: ToolCall) -> ToolResult | None:
        refusal = self._registry.check(call)
        if refusal is not None:
            self._record(Outcome(call, refusal))
        return refusal

    def preview(self, call: ToolCall) -> str:
        return self._registry.preview(call)

    def execute(self, call: ToolCall) -> ToolResult:
        result = self._registry.execute(call)
        self._record(Outcome(call, result))
        return result


class _Conversation:
    """Everything that belongs to one Conversation, so that it can be replaced whole."""

    def __init__(
        self,
        provider: LLMProvider,
        identity: str,
        policy: ContextPolicy,
        controller: TurnController,
        on_turn: Callable[[_Conversation, Turn], None],
        on_step: Callable[[_Conversation, Outcome], None],
    ) -> None:
        self.store = Store()
        self.at_start = self.store.snapshot()
        self.provider = _AbandonableProvider(provider)
        archive = ContextArchive(policy.max_tool_result_tokens)
        registry = _Watched(
            build_registry(self.store, archive), lambda outcome: on_step(self, outcome)
        )
        self.context = ContextManager(
            identity, policy, archive, complete=self.provider.complete, risk=registry.risk
        )
        self.loop = AgentLoop(
            self.provider,
            registry,
            ApprovalGate(registry, deny_all),
            self.context,
            controller=controller,
            on_turn=lambda turn: on_turn(self, turn),
        )
        # The measures at the last Run kept: those of a Run not kept are dropped by the next one.
        self.kept = self.context.measures
        limits = Limits(controller.max_turns, controller.max_seconds, controller.max_tokens)
        self.state = ConversationState(str(uuid.uuid4()), False, limits, ())


def _start_thread(job: Callable[[], None]) -> None:
    threading.Thread(target=job, name="iris-run", daemon=True).start()


def _log_fault(what: str, error: BaseException) -> None:
    """One error record with the type and where it was raised, never the text of the error."""
    frames = "".join(
        f'\n  File "{frame.filename}", line {frame.lineno}, in {frame.name}'
        for frame in traceback.extract_tb(error.__traceback__)
    )
    _log.error("%s: %s%s", what, type(error).__name__, frames)


def _unsent(store: Store, turn: Turn) -> tuple[Unsent, ...]:
    """The messages denied in the Turn, whose arguments the registry has already checked."""
    found = []
    for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
        if call.name != send_message.SPEC.name or Outcome(call, result).status != "denied":
            continue
        arguments = json.loads(call.arguments)
        contact = send_message.find_recipient(store, arguments["to"], arguments.get("channel"))
        text = arguments["text"].strip()
        found.append(
            Unsent(turn.index, position, contact.name, contact.channel, contact.address, text)
        )
    return tuple(found)


class LiveConversation:
    """The open Conversation; every method may be called from any thread.

    At most one Run of it is in progress. After `restart` or `close` nothing the Run left behind
    does reaches the state, and it sends no further request.

    `on_run` is called in the thread of each Run kept, after the state shows it. The next Run may
    start as soon as the state shows the end of one, so two calls may overlap. `spawn` runs a job,
    in a daemon thread unless told otherwise.
    """

    def __init__(
        self,
        provider: LLMProvider,
        identity: str,
        *,
        policy: ContextPolicy,
        controller: TurnController,
        on_run: Callable[[AgentRun, ContextMeasures], None] | None = None,
        spawn: Callable[[Callable[[], None]], None] = _start_thread,
    ) -> None:
        self._on_run = on_run
        self._spawn = spawn
        self._lock = threading.Lock()  # held to read or replace a state, never during a Run
        self._new = lambda: _Conversation(
            provider, identity, policy, controller, self._add_turn, self._add_step
        )
        self._open = self._new()
        self._effects: tuple[dict, dict] | None = None  # set once closed

    def state(self) -> ConversationState:
        with self._lock:
            return self._open.state

    def ask(self, conversation: str, text: str, *, protected: bool = False) -> None:
        """Open an exchange for the request and return at once; its Run goes on by itself.

        Raises `Closed`, `Busy` or, for a blank text, `ValueError`: nothing changes then.
        """
        request = _SURROGATES.sub("\ufffd", text).strip()
        with self._lock:
            current = self._open
            state = current.state
            self._check_open(conversation)
            if state.working:
                raise Busy
            if is_blank(request):
                raise ValueError("the request is blank")
            exchanges = (*state.exchanges, Exchange(request, protected))
            current.state = replace(state, working=True, exchanges=exchanges)
        try:
            self._spawn(lambda: self._pursue(current, request, protected))
        except Exception as error:  # e.g. no more threads: IRIS must not stay at work for ever
            self._fail(current, error)

    def restart(self, conversation: str) -> None:
        """Open a new Conversation, abandoning the Run in progress; `Closed` for another id."""
        with self._lock:
            self._check_open(conversation)
            new = self._new()
            self._open.provider.abandoned = True
            self._open = new

    def close(self) -> tuple[dict, dict]:
        """Abandon the Run in progress and refuse any later action.

        Returns the Mock store of the open Conversation at its start and now; again, the same.
        """
        with self._lock:
            if self._effects is None:
                self._open.provider.abandoned = True
                self._effects = (self._open.at_start, self._open.store.snapshot())
            return self._effects

    def _check_open(self, conversation: str) -> None:
        """Called with the lock held."""
        if self._effects is not None or conversation != self._open.state.id:
            raise Closed

    def _pursue(self, conversation: _Conversation, request: str, protected: bool) -> None:
        try:
            run = conversation.loop.run(request)
            conversation.context.keep(run, protected=protected)
        except _Abandoned:
            return
        except BaseException as error:  # nobody else would see it: not even SystemExit is let go
            self._fail(conversation, error)
            return
        # Read before the exchange ends: from then on another Run may be changing them.
        measures = conversation.context.measures
        reduced = self._reduced(conversation)
        conversation.kept = measures
        ended = {"turns": tuple(run.turns), "run": run, **reduced}
        if not self._update(conversation, working=False, **ended) or self._on_run is None:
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
            unsent=(*exchange.unsent, *_unsent(conversation.store, turn)),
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

    def _fail(self, conversation: _Conversation, error: BaseException) -> None:
        """End the exchange without a Run: the Context will never hold its request."""
        if isinstance(error, ConfigError):
            failure = Failure(Fault.ACCESS, one_line(str(error)))
        else:
            failure = Failure(Fault.UNEXPECTED, type(error).__name__)
        shown = self._update(
            conversation, working=False, failure=failure, compacted=False, restarted=False
        )
        if shown and failure.fault is Fault.UNEXPECTED:
            _log_fault("a request failed", error)

    @staticmethod
    def _reduced(conversation: _Conversation) -> dict[str, bool]:
        """Whether the Context was compacted or restarted since the request was opened."""
        now, before = conversation.context.measures, conversation.kept
        return {
            "compacted": now.compactions > before.compactions,
            "restarted": now.restarts > before.restarts,
        }

    def _update(self, conversation: _Conversation, *, working: bool, **changes: object) -> bool:
        """Replace the state with one whose last exchange has the changes.

        False, and nothing changes, when the Conversation was abandoned.
        """
        with self._lock:
            if conversation.provider.abandoned:
                return False
            state = conversation.state
            *earlier, last = state.exchanges
            exchanges = (*earlier, replace(last, **changes))
            conversation.state = replace(state, working=working, exchanges=exchanges)
            return True
