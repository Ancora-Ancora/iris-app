"""The agent of the framework behind the loop: LangChain decides when to ask again, IRIS the rest.

The only module that knows the framework, with `deep_agent.py`, which builds the same Agent on the
complete harness. The model is reached through `LLMProvider`, the tools through
`handle_calls`, and each request is the Context built by the `ContextManager`.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

# Variables of the framework that break it, at import or at each Run; none of them is for IRIS.
_IGNORED = ("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "LANGCHAIN_TRACING", "LANGCHAIN_HANDLER")


def _ignore_environment() -> None:
    for name in _IGNORED:
        os.environ.pop(name, None)


_ignore_environment()

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langsmith import tracing_context
from pydantic import PrivateAttr

from iris.gates.approval import ApprovalGate
from iris.harness.budget import BudgetExhausted, RunBudget
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.images import open_image
from iris.harness.problems import one_line
from iris.harness.tool_turn import Outcome, handle_calls, offered
from iris.harness.turn_controller import Stop, TurnController, limit_sentence
from iris.schemas.context import ContextBudgetExceeded, Images, Message, as_provider_dict
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.media import Content, text_of
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.text import is_blank, visible_only
from iris.tools.registry import ToolRegistry

_log = logging.getLogger("iris.harness.loop")  # the name the commands know: the way in is there

_NOT_APPROVED = "The action was not performed: it was not approved."
_STEPS_PER_TURN = 4  # of the framework: before the model, the model, after it, the tools


@dataclass(frozen=True)
class _Parts:
    """What the Runs of an Agent are made with."""

    provider: LLMProvider
    registry: ToolRegistry
    gate: ApprovalGate
    context: ContextManager
    controller: TurnController
    on_turn: Callable[[Turn], None] | None
    budget: RunBudget | None
    model: str
    images: Images


class _RunInProgress:
    """One Run: what happened so far, the next request, and how it ends."""

    def __init__(self, parts: _Parts, request: Content) -> None:
        self._parts = parts
        self.id = str(uuid.uuid4())
        self._started_at = parts.controller.clock()
        parts.context.start(request, at=self._started_at)
        self._turns: list[Turn] = []
        self._outcomes: list[Outcome] = []
        self._response: LLMResponse | None = None  # the last one, until its Turn is recorded
        self._denied = False  # a call was denied: one last request, without tools
        self.results: list[str] = []  # of the calls of the last Turn, for the framework
        self.ended: AgentRun | None = None

    def may_ask(self) -> bool:
        """Whether another request may be sent; when it may not, the Run is ended."""
        controller = self._parts.controller
        check = controller.check_budget if self._denied else controller.check
        stop = check(self._so_far()) or self._spent()
        if stop is None:
            return True
        if self._denied:
            self._finish(StopReason.DENIED, None, self._not_approved())
        else:
            self._stopped(stop)
        return False

    def ask(self) -> LLMResponse:
        """One request on the Context the manager builds for the Run so far."""
        parts = self._parts
        tools = None if self._denied else offered(parts.registry)
        parts.context.offer(tools)
        messages = [as_provider_dict(m, parts.images) for m in parts.context.build(self._so_far())]
        # Again: the context may have asked for a summary, on the same budget.
        if parts.budget is not None:
            parts.budget.require(parts.model)
        response = parts.provider.complete(messages, tools)
        if parts.budget is not None:
            parts.budget.charge(response.usage, parts.model)
        self._response = response
        return response

    def answered(self) -> None:
        """Handle the calls of the last response, record its Turn, end the Run when it is over."""
        response, self._response = self._response, None
        handled: Sequence[Outcome] = ()
        if not self._denied:
            handled = handle_calls(
                response.tool_calls, response.finish_reason, self._parts.registry, self._parts.gate
            )
        self._outcomes.extend(handled)
        self.results = [o.message for o in handled]
        turn = Turn(
            len(self._turns) + 1,
            list(response.tool_calls),
            [o.result for o in handled],
            response.content or None,
            response.usage,
            response.finish_reason,
        )
        self._turns.append(turn)
        self._notify(turn)
        if self._denied:
            text = self._not_approved() if is_blank(response.content) else response.content
            self._finish(StopReason.DENIED, None, text)
        elif not response.tool_calls:
            self._final(response)
        else:
            self._denied = any(o.status == "denied" for o in handled)

    def failed(self, error: ProviderError | ContextBudgetExceeded | BudgetExhausted) -> None:
        """End the Run on a request that could not be sent or answered."""
        if self._denied:
            _log.warning("final request after a denial failed: %s", one_line(str(error)))
            self._finish(StopReason.DENIED, None, self._not_approved())
        elif isinstance(error, BudgetExhausted):  # by who shares it, while the model was answering
            self._stopped(Stop(StopReason.MAX_COST, str(error)))
        elif isinstance(error, ContextBudgetExceeded):
            why = "the context does not fit its budget"
            self._finish(StopReason.ERROR, str(error), self._unfinished(why))
        else:
            why = "the model could not be reached"
            self._finish(StopReason.ERROR, one_line(str(error)), self._unfinished(why))

    def _final(self, response: LLMResponse) -> None:
        if response.finish_reason == "stop":
            text = response.content
            if is_blank(text):
                text = f"The model gave no answer text. {self._happened()}"
            self._finish(StopReason.COMPLETED, None, text)
            return
        detail = f"the model's answer was incomplete (finish reason {response.finish_reason})"
        parts = [f"I stopped before finishing: {detail}."]
        if not is_blank(response.content):
            parts.append(visible_only(response.content))
        self._finish(StopReason.ERROR, detail, "\n".join([*parts, self._happened()]))

    def _stopped(self, stop: Stop) -> None:
        self._finish(stop.reason, stop.detail, f"{limit_sentence(stop)}\n{self._happened()}")

    def _finish(self, reason: StopReason, detail: str | None, text: str) -> None:
        self.ended = AgentRun(
            self.id, self._turns, text, reason, self._usage(), self._started_at,
            self._parts.controller.clock(), detail,
        )

    def _so_far(self) -> AgentRun:
        return AgentRun(self.id, self._turns, None, None, self._usage(), self._started_at, None)

    def _usage(self) -> Usage:
        return Usage(
            sum(t.usage.input_tokens for t in self._turns),
            sum(t.usage.output_tokens for t in self._turns),
        )

    def _spent(self) -> Stop | None:
        budget = self._parts.budget
        reason = None if budget is None else budget.refusal(self._parts.model)
        return None if reason is None else Stop(StopReason.MAX_COST, reason)

    def _happened(self) -> str:
        lines = [o.line for o in self._outcomes] or ["No action was taken."]
        return "\n".join(["What happened:", *lines])

    def _not_approved(self) -> str:
        return f"{_NOT_APPROVED}\n{self._happened()}"

    def _unfinished(self, why: str) -> str:
        return f"I stopped before finishing: {why}.\n{self._happened()}"

    def _notify(self, turn: Turn) -> None:
        if self._parts.on_turn is None:
            return
        try:
            self._parts.on_turn(turn)
        except Exception:
            _log.exception("on_turn callback failed")


class _Bridge(BaseChatModel):
    """The chat component of the framework: it passes the request on to the Run.

    A call goes back named by its position, because the ids of a model may be missing or repeated;
    its arguments stay with the Run, which checks them as the model wrote them.
    """

    _run: _RunInProgress = PrivateAttr()

    def __init__(self, run: _RunInProgress) -> None:
        super().__init__()
        self._run = run

    @property
    def _llm_type(self) -> str:
        return "iris"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> BaseChatModel:
        return self  # the Run knows which to offer

    def _generate(
        self, messages: list, stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        response = self._run.ask()
        named = [
            {"name": call.name, "args": {}, "id": str(i)}
            for i, call in enumerate(response.tool_calls)
        ]
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(response.content or "", tool_calls=named))]
        )


class _RunMiddleware(AgentMiddleware):
    """Puts the Run around each step of the framework."""

    def __init__(self, run: _RunInProgress) -> None:
        super().__init__()
        self._run = run

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return None if self._run.may_ask() else {"jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        # Here, and not in `wrap_tool_call`: the framework calls that from several threads, in any
        # order, while this runs in the thread of the caller, where Ctrl-C arrives.
        self._run.answered()
        return None if self._run.ended is None else {"jump_to": "end"}

    def wrap_tool_call(self, request: Any, handler: Any) -> ToolMessage:
        call = request.tool_call
        return ToolMessage(self._run.results[int(call["id"])], tool_call_id=call["id"], name=call["name"])


def _never(**arguments: Any) -> None:
    raise RuntimeError("a tool is reached only through handle_calls")


class Agent:
    """Pursues requests of one Conversation; made by `build_agent` or `build_deep_agent`.

    `make_graph` is `create_agent`, or a function that takes the same arguments.
    """

    def __init__(
        self, make_graph: Callable[..., Any], parts: _Parts, checkpointer: BaseCheckpointSaver | None, keeps: bool
    ) -> None:
        self._make_graph = make_graph
        self._parts = parts
        self._checkpointer = checkpointer
        self._keeps = keeps

    def invoke(self, messages: list[Message]) -> AgentRun:
        """The Run that pursues the new message; the history is the one of the Context."""
        if len(messages) != 1 or messages[0].role != "user":
            raise ValueError("a Run starts from one message of the person")
        content = messages[0].content
        run = _RunInProgress(self._parts, content)
        tools = [
            StructuredTool(name=s.name, description=s.description, args_schema=s.parameters, func=_never)
            for s in self._parts.registry.specs()
        ]
        graph = self._make_graph(
            _Bridge(run),
            tools,
            middleware=[_RunMiddleware(run)],
            checkpointer=self._checkpointer,
        )
        config = {
            "configurable": {"thread_id": run.id},
            # Above what the limit of Turns allows: ours is the one that ends a Run.
            "recursion_limit": _STEPS_PER_TURN * (self._parts.controller.max_turns + 2),
        }
        _ignore_environment()
        try:
            with tracing_context(enabled=False):  # nothing goes to a tracing service, ever
                graph.invoke({"messages": [HumanMessage(text_of(content))]}, config)
        except (ProviderError, ContextBudgetExceeded, BudgetExhausted) as error:
            run.failed(error)
        if run.ended is None:
            raise RuntimeError("the framework stopped before the Run ended")
        if self._keeps:
            self._parts.context.keep(run.ended, protected=messages[0].pinned)
        return run.ended


def agent_on(
    make_graph: Callable[..., Any],
    tools: ToolRegistry,
    system_prompt: str,
    checkpointer: BaseCheckpointSaver | None,
    provider: LLMProvider,
    gate: ApprovalGate,
    context: ContextManager | None,
    controller: TurnController | None,
    on_turn: Callable[[Turn], None] | None,
    budget: RunBudget | None,
    model: str,
    images: Images,
) -> Agent:
    """What the builders share: they differ only in the function that makes the graph."""
    own = context is None
    parts = _Parts(
        provider, tools, gate, ContextManager(system_prompt) if own else context,
        controller or TurnController(), on_turn, budget, model, images,
    )
    return Agent(make_graph, parts, checkpointer, keeps=own)


def build_agent(
    tools: ToolRegistry,
    system_prompt: str,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    provider: LLMProvider,
    gate: ApprovalGate,
    context: ContextManager | None = None,
    controller: TurnController | None = None,
    on_turn: Callable[[Turn], None] | None = None,
    budget: RunBudget | None = None,
    model: str = "",
    images: Images = open_image,
) -> Agent:
    """An Agent on the minimal harness of the framework.

    With a `context` the system prompt is the one it holds, and the caller keeps each finished Run
    in it; without, the Agent has its own. `checkpointer`, when given, holds the steps of
    the Run in progress: never the Conversation, which is the Context's. `images` gives the copy
    to send of an image by its name.
    """
    return agent_on(
        create_agent, tools, system_prompt, checkpointer,
        provider, gate, context, controller, on_turn, budget, model, images,
    )
