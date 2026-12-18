"""Owner of the context of every request: rebuilds it from the Run, bounds it, measures it."""

import logging
from datetime import datetime

from iris.harness.context_archive import ContextArchive, split_lines
from iris.harness.now import date_line
from iris.harness.tokens import estimate, message_tokens, tools_tokens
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
EXCERPT_TOKENS = 200

_log = logging.getLogger(__name__)


class ContextManager:
    def __init__(
        self,
        system: str,
        policy: ContextPolicy = ContextPolicy(),
        archive: ContextArchive | None = None,
    ) -> None:
        if archive is not None and archive.max_read_tokens > policy.max_tool_result_tokens:
            raise ValueError(
                f"the archive may read {archive.max_read_tokens} tokens, "
                f"above the result threshold of {policy.max_tool_result_tokens}"
            )
        self._system = system
        self._policy = policy
        self._archive = archive if archive is not None else ContextArchive(policy.max_tool_result_tokens)
        self._request: str | None = None
        self._tools: list[dict] | None = None
        self._measures: list[RequestMeasure] = []
        self._previous: tuple[list[dict] | None, list[Message]] | None = None
        self._excerpts: dict[tuple[str, int, int], str] = {}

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
            for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
                data = Outcome(call, result).message
                content = data["content"]
                if result.error is None:
                    content = self._excerpt(run.run_id, turn.index, position, content) or content
                tail.append(Message("tool", content, tool_call_id=data["tool_call_id"]))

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

    def _excerpt(self, run_id: str, turn: int, position: int, content: str) -> str | None:
        """The Excerpt replacing an oversized result, archiving it once; None to keep it whole."""
        key = (run_id, turn, position)
        if key in self._excerpts:
            return self._excerpts[key]
        if estimate(content) <= self._policy.max_tool_result_tokens:
            return None
        try:
            ref = self._archive.save(content, "tool_result")
        except Exception as error:
            _log.warning(
                "could not archive a tool result (turn %d, call %d): %s", turn, position, type(error).__name__
            )
            return None
        n, t, split = self._archive.size(ref)
        lines, _ = split_lines(content)
        shown = [lines[0]]
        for line in lines[1:]:
            if estimate("\n".join([*shown, line])) > EXCERPT_TOKENS:
                break
            shown.append(line)
        k = len(shown)
        head = (
            f"[archived result {ref}: {n} lines, about {t} tokens; the first {k} lines follow. "
            f'Read on with read_archive(ref="{ref}", offset={k})]'
        )
        notice = ["[Lines longer than 200 characters were split.]"] if split else []
        self._excerpts[key] = "\n".join([head, *notice, *shown])
        return self._excerpts[key]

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

