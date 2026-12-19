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
from iris.schemas.run import AgentRun, Turn
from iris.schemas.text import is_blank
from iris.tools import build_registry, send_message

_SURROGATES = re.compile("[\ud800-\udfff]")
_log = logging.getLogger(__name__)


class Busy(Exception):
    """A Run of the open Conversation is in progress."""


class Closed(Exception):
    """The id is not the one of the open Conversation."""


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

    @property
    def ended(self) -> bool:
        return self.run is not None or self.failure is not None


@dataclass(frozen=True)
class ConversationState:
    id: str
    working: bool
    limits: Limits
    exchanges: tuple[Exchange, ...]


class _Conversation:
    """Everything that belongs to one Conversation, so that it can be replaced whole."""

    def __init__(
        self,
        provider: LLMProvider,
        identity: str,
        policy: ContextPolicy,
        controller: TurnController,
        on_turn: Callable[[_Conversation, Turn], None],
    ) -> None:
        self.store = Store()
        archive = ContextArchive(policy.max_tool_result_tokens)
        registry = build_registry(self.store, archive)
        self.context = ContextManager(
            identity, policy, archive, complete=provider.complete, risk=registry.risk
        )
        self.loop = AgentLoop(
            provider,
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

    At most one Run is in progress. `on_run` is called in the thread of each Run kept, after the
    state shows it. `spawn` runs a job, in a daemon thread unless told otherwise.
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
        self._open = _Conversation(provider, identity, policy, controller, self._add_turn)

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
            if conversation != state.id:
                raise Closed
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

    def _pursue(self, conversation: _Conversation, request: str, protected: bool) -> None:
        try:
            run = conversation.loop.run(request)
            conversation.context.keep(run, protected=protected)
        except BaseException as error:  # nobody else would see it: not even SystemExit is let go
            self._fail(conversation, error)
            return
        # Read before the exchange ends: from then on another Run may be changing them.
        measures = conversation.context.measures
        reduced = self._reduced(conversation)
        conversation.kept = measures
        self._update(conversation, working=False, turns=tuple(run.turns), run=run, **reduced)
        if self._on_run is None:
            return
        try:
            self._on_run(run, measures)
        except Exception as error:
            _log_fault("on_run callback failed", error)

    def _add_turn(self, conversation: _Conversation, turn: Turn) -> None:
        exchange = conversation.state.exchanges[-1]  # only the thread of its Run changes it
        self._update(
            conversation,
            working=True,
            turns=(*exchange.turns, turn),
            unsent=(*exchange.unsent, *_unsent(conversation.store, turn)),
            **self._reduced(conversation),
        )

    def _fail(self, conversation: _Conversation, error: BaseException) -> None:
        """End the exchange without a Run: the Context will never hold its request."""
        if isinstance(error, ConfigError):
            failure = Failure(Fault.ACCESS, one_line(str(error)))
        else:
            failure = Failure(Fault.UNEXPECTED, type(error).__name__)
            _log_fault("a request failed", error)
        self._update(
            conversation, working=False, failure=failure, compacted=False, restarted=False
        )

    @staticmethod
    def _reduced(conversation: _Conversation) -> dict[str, bool]:
        """Whether the Context was compacted or restarted since the request was opened."""
        now, before = conversation.context.measures, conversation.kept
        return {
            "compacted": now.compactions > before.compactions,
            "restarted": now.restarts > before.restarts,
        }

    def _update(self, conversation: _Conversation, *, working: bool, **changes: object) -> None:
        """Replace the state with one whose last exchange has the changes."""
        with self._lock:
            state = conversation.state
            *earlier, last = state.exchanges
            exchanges = (*earlier, replace(last, **changes))
            conversation.state = replace(state, working=working, exchanges=exchanges)
