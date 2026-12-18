"""Owner of the context of every request: rebuilds it from the Run, bounds it, measures it."""

import logging
from datetime import datetime

from iris.harness.context_archive import ContextArchive
from iris.harness.now import date_line
from iris.harness.tokens import message_tokens, tools_tokens
from iris.harness.tool_turn import Outcome
from iris.schemas.context import (
    ContextBudgetExceeded,
    ContextMeasures,
    ContextPolicy,
    Message,
    RequestMeasure,
)
from iris.schemas.run import AgentRun

MAX_EXTRA = 5

_log = logging.getLogger(__name__)


class ContextManager:
    def __init__(
        self,
        system: str,
        policy: ContextPolicy = ContextPolicy(),
        archive: ContextArchive | None = None,
    ) -> None:
        self._system = system
        self._policy = policy
        self._archive = archive or ContextArchive(policy.max_tool_result_tokens)
        self._request: str | None = None
        self._tools: list[dict] | None = None
        self._measures: list[RequestMeasure] = []
        self._previous: tuple[list[dict] | None, list[Message]] | None = None

    def start(self, request: str, *, at: datetime) -> None:
        self._request = f"{date_line(at)}\n\n{request}"
        self._measures = []
        self._previous = None

    def offer(self, tools: list[dict] | None) -> None:
        self._tools = tools

    @property
    def measures(self) -> ContextMeasures:
        return ContextMeasures(tuple(self._measures))

    def build(self, run: AgentRun, extra: list | None = None) -> list[Message]:
        if self._request is None:
            raise RuntimeError("build called before start")
        items = list(extra or [])
        if any(item.role != "user" for item in items):
            raise ValueError("extra items must have the role user")
        items = items[:MAX_EXTRA]

        head = [Message("system", self._system, pinned=True)]
        head += [Message("system", text, pinned=True) for text in self._policy.always_include]
        tail = [Message("user", self._request)]
        for turn in run.turns:
            tail.append(Message("assistant", turn.message or "", tool_calls=list(turn.proposed_calls)))
            for call, result in zip(turn.proposed_calls, turn.results):
                data = Outcome(call, result).message
                tail.append(Message("tool", data["content"], tool_call_id=data["tool_call_id"]))

        fixed = (tools_tokens(self._tools) if self._tools else 0) + sum(
            message_tokens(m) for m in head + tail
        )
        needed = fixed + sum(message_tokens(m) for m in items)
        while items and needed > self._policy.max_tokens:
            needed -= message_tokens(items.pop())
        if needed > self._policy.max_tokens:
            raise ContextBudgetExceeded(needed, self._policy.max_tokens)

        messages = head + items + tail
        self._record(messages, needed)
        return messages

    def _record(self, messages: list[Message], tokens: int) -> None:
        reused = 0
        if self._previous is not None and self._previous[0] == self._tools:
            reused = tools_tokens(self._tools) if self._tools else 0
            for old, new in zip(self._previous[1], messages):
                if old != new:
                    break
                reused += message_tokens(new)
        self._previous = (self._tools, messages)
        self._measures.append(RequestMeasure(tokens, reused))
        _log.info("context %d: about %d tokens, %d reused", len(self._measures), tokens, reused)
