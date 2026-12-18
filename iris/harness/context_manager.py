"""Owner of the context of every request: rebuilds it from the Conversation, bounds it, measures it."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction

from iris.harness.compaction import render, split, summary_message, summary_request
from iris.harness.context_archive import ContextArchive, split_lines
from iris.harness.now import date_line
from iris.harness.tokens import estimate, message_tokens, tools_tokens
from iris.harness.tool_turn import DENIED, Outcome
from iris.schemas.context import (
    ContextBudgetExceeded,
    ContextMeasures,
    ContextPolicy,
    Message,
    RequestMeasure,
    as_provider_dict,
)
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.run import AgentRun, Turn
from iris.schemas.text import is_blank
from iris.schemas.tools import RiskLevel

MAX_EXTRA = 5
EXCERPT_TOKENS = 200

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _KeptRun:
    request: str  # dated, as it was sent
    run: AgentRun
    protected: bool


@dataclass(frozen=True)
class _Checkpoint:
    """What stands in the Context for the first `length` messages of the transcript."""

    length: int = 0
    messages: tuple[Message, ...] = ()
    request: int | None = None  # position in `messages` of the request in progress, when there


@dataclass(frozen=True)
class _Progress:
    """What the requests sent so far leave behind; replaced, never changed in place."""

    requests: tuple[RequestMeasure, ...] = ()
    previous: tuple[list[dict] | None, list[dict]] | None = None  # Tools and messages last sent
    checkpoint: _Checkpoint = _Checkpoint()
    tried: int | None = None  # transcript length at the last attempt to compact, whatever its result
    compactions: int = 0
    summaries: Usage = Usage(0, 0)


class _NoSummary(Exception):
    """A summary cannot be had; the text goes to the log, so it never holds conversation text."""


class ContextManager:
    """The Context of one Conversation: per Run `start`, then `offer` and `build`, then `keep`."""

    def __init__(
        self,
        system: str,
        policy: ContextPolicy = ContextPolicy(),
        archive: ContextArchive | None = None,
        *,
        complete: Callable[[list[dict]], LLMResponse] | None = None,
        risk: Callable[[str], RiskLevel | None] | None = None,
    ) -> None:
        if archive is not None and archive.max_read_tokens > policy.max_tool_result_tokens:
            raise ValueError(
                f"the archive may read {archive.max_read_tokens} tokens, "
                f"above the result threshold of {policy.max_tool_result_tokens}"
            )
        self._system = system
        self._policy = policy
        self._archive = archive if archive is not None else ContextArchive(policy.max_tool_result_tokens)
        self._complete = complete
        self._risk = risk
        self._kept: list[_KeptRun] = []
        self._request: str | None = None
        self._tools: list[dict] | None = None
        self._progress = _Progress()
        self._progress_at_keep = self._progress
        self._excerpts: dict[tuple[str, int, int], str] = {}
        self._references: dict[str, tuple[str, ...]] = {}  # by text of each summary written here

    def start(self, request: str, *, at: datetime) -> None:
        """Open a request; a Run not kept is dropped, with its measures and compactions."""
        self._request = f"{date_line(at)}\n\n{request}"
        self._progress = self._progress_at_keep

    def keep(self, run: AgentRun, *, protected: bool = False) -> None:
        """Add the finished Run of the open request to the Conversation and close the request."""
        if self._request is None:
            raise RuntimeError("keep called with no open request")
        if run.final_message is None or run.stop_reason is None:
            raise ValueError("only a finished run can be kept")
        self._kept.append(_KeptRun(self._request, run, protected))
        self._request = None
        checkpoint = self._progress.checkpoint
        if checkpoint.request is not None:
            messages = list(checkpoint.messages)
            messages[checkpoint.request] = replace(messages[checkpoint.request], pinned=protected)
            checkpoint = _Checkpoint(checkpoint.length, tuple(messages))
            self._progress = replace(self._progress, checkpoint=checkpoint)
        self._progress_at_keep = self._progress

    def offer(self, tools: list[dict] | None) -> None:
        self._tools = tools

    @property
    def measures(self) -> ContextMeasures:
        progress = self._progress
        return ContextMeasures(
            progress.requests, compactions=progress.compactions, summaries=progress.summaries
        )

    def build(self, run: AgentRun, extra: list | None = None) -> list[Message]:
        """The Context of the next request of the open Run, whose Turns are all handled.

        It may call the model, at most once for each length of the Conversation, to compact it.
        """
        if self._request is None:
            raise RuntimeError("build called with no open request")
        items = list(extra or [])
        if any(item.role != "user" for item in items):
            raise ValueError("extra items must have the role user")
        items = items[:MAX_EXTRA]

        head = [Message("system", self._system, pinned=True)]
        head += [Message("system", text, pinned=True) for text in self._policy.always_include]
        transcript, opening = self._reduced(head, *self._transcript(self._request, run))

        fixed = (tools_tokens(self._tools) if self._tools else 0) + sum(
            message_tokens(m) for m in head + transcript
        )
        needed = fixed + sum(message_tokens(m) for m in items)
        while items and needed > self._policy.max_tokens:
            needed -= message_tokens(items.pop())
        if needed > self._policy.max_tokens:
            raise ContextBudgetExceeded(needed, self._policy.max_tokens)

        messages = head + transcript[:opening] + items + transcript[opening:]
        self._record(messages, needed)
        return messages

    def should_compact(self, messages: list[Message]) -> bool:
        """Whether the messages with the Tools offered exceed the share; a share of 1 is never exceeded."""
        if self._policy.compact_threshold >= 1:
            return False
        # The share as written: 0.29 * 100 is below 29 in binary floating point.
        limit = Fraction(str(self._policy.compact_threshold)) * self._policy.max_tokens
        tools = tools_tokens(self._tools) if self._tools else 0
        return tools + sum(message_tokens(m) for m in messages) > limit

    def compact(self, messages: list[Message]) -> list[Message]:
        """The messages with the older part archived and replaced by one summary.

        The same messages when there is nothing to replace or no summary can be had.
        """
        head, replaced, kept, recent = split(messages, self._policy.keep_recent)
        if self._complete is None or all(self._references_of(m) for m in replaced):
            return messages
        try:
            summary = self._summarise(replaced)
        except _NoSummary as reason:
            _log.warning("the conversation was not summarised: %s", reason)
            return messages
        return [*head, summary, *kept, *recent]

    def _summarise(self, replaced: list[Message]) -> Message:
        """Archive the messages, then ask for the summary that replaces them."""
        request = summary_request(replaced)
        needed = sum(message_tokens(m) for m in request)
        if needed > self._policy.max_tokens:
            raise _NoSummary(
                f"its request of about {needed} tokens exceeds the budget of {self._policy.max_tokens}"
            )
        try:
            ref = self._archive.save(render(replaced), "compacted")
        except Exception as error:
            raise _NoSummary(f"could not archive the original ({type(error).__name__})") from error
        text = self._ask(request)
        refs = (*(old for m in replaced for old in self._references_of(m)), ref)
        summary = summary_message(text, refs)
        size = message_tokens(summary)
        if size >= sum(message_tokens(m) for m in replaced):
            raise _NoSummary("the summary is not shorter than what it replaces")
        self._references[summary.content] = refs
        self._progress = replace(self._progress, compactions=self._progress.compactions + 1)
        _log.info(
            "compaction: %d messages archived as %s, summary of about %d tokens", len(replaced), ref, size
        )
        return summary

    def _ask(self, request: list[Message]) -> str:
        """The model's text for a summary request; its usage counts even when it is refused."""
        try:
            response = self._complete([as_provider_dict(m) for m in request])
        except Exception as error:
            raise _NoSummary(f"the model call failed ({type(error).__name__})") from error
        spent, usage = self._progress.summaries, response.usage
        total = Usage(spent.input_tokens + usage.input_tokens, spent.output_tokens + usage.output_tokens)
        self._progress = replace(self._progress, summaries=total)
        if response.tool_calls:
            raise _NoSummary("the model asked for tools")
        if response.finish_reason != "stop":
            raise _NoSummary(f"the summary was incomplete (finish reason {response.finish_reason})")
        if is_blank(response.content):
            raise _NoSummary("the summary was blank")
        return response.content

    def _references_of(self, message: Message) -> tuple[str, ...]:
        """The Archive references of a summary written by this manager; empty for any other message."""
        return self._references.get(message.content, ()) if message.role == "user" else ()

    def _reduced(
        self, head: list[Message], transcript: list[Message], opening: int
    ) -> tuple[list[Message], int]:
        """The messages after the head, compacted when due, and the position of the request in progress."""
        length = len(transcript)
        checkpoint = self._progress.checkpoint
        messages = [*checkpoint.messages, *transcript[checkpoint.length :]]
        if checkpoint.request is not None:
            opening = checkpoint.request
        else:
            opening += len(checkpoint.messages) - checkpoint.length
        if length == self._progress.tried or not self.should_compact(head + messages):
            return messages, opening

        compacted = self.compact(head + messages)[len(head) :]
        self._progress = replace(self._progress, tried=length)
        if compacted == messages:
            return messages, opening
        request = messages[opening]  # pinned, so compaction keeps this very object
        opening = next(i for i, m in enumerate(compacted) if m is request)
        checkpoint = _Checkpoint(length, tuple(compacted), opening)
        self._progress = replace(self._progress, checkpoint=checkpoint)
        return compacted, opening

    def _transcript(self, request: str, run: AgentRun) -> tuple[list[Message], int]:
        """Every message after the head, and the position of the request in progress.

        It only grows: later Turns and Runs add messages after those already there. The content of
        one may still change: a result whose archiving failed is whole, and archiving it is tried
        again at each build. What a checkpoint already holds stays as it was.
        """
        messages: list[Message] = []
        for kept in self._kept:
            messages.append(Message("user", kept.request, pinned=kept.protected))
            turns = kept.run.turns
            if turns and not turns[-1].results:  # the answer, or calls never handled
                turns = turns[:-1]
            messages += self._turn_messages(kept.run.run_id, turns)
            messages.append(Message("assistant", kept.run.final_message or ""))
        opening = len(messages)
        messages.append(Message("user", request, pinned=True))
        messages += self._turn_messages(run.run_id, run.turns)
        return messages, opening

    def _turn_messages(self, run_id: str, turns: Sequence[Turn]) -> list[Message]:
        messages: list[Message] = []
        for turn in turns:
            pinned, whole = self._protection(turn)
            messages.append(
                Message("assistant", turn.message or "", pinned=pinned, tool_calls=list(turn.proposed_calls))
            )
            for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
                data = Outcome(call, result).message
                content = data["content"]
                if result.error is None and not whole:
                    content = self._excerpt(run_id, turn.index, position, content) or content
                messages.append(Message("tool", content, tool_call_id=data["tool_call_id"], pinned=pinned))
        return messages

    def _protection(self, turn: Turn) -> tuple[bool, bool]:
        """Whether the Turn is pinned, and whether its results stay whole.

        Without `risk` any successful call may be critical: it is pinned, but Excerpts still apply.
        """
        denied = any(result.error == DENIED for result in turn.results)
        done = [c.name for c, result in zip(turn.proposed_calls, turn.results) if result.error is None]
        if self._risk is None:
            return denied or bool(done), denied
        protected = denied or any(self._risk(name) is RiskLevel.CRITICAL for name in done)
        return protected, protected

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
        sent = [as_provider_dict(m) for m in messages]
        previous = self._progress.previous
        reused = 0
        if previous is not None and previous[0] == self._tools:
            reused = tools_tokens(self._tools) if self._tools else 0
            for old, new, message in zip(previous[1], sent, messages):
                if old != new:
                    break
                reused += message_tokens(message)
        requests = (*self._progress.requests, RequestMeasure(tokens, reused))
        self._progress = replace(self._progress, requests=requests, previous=(self._tools, sent))
        _log.info("context %d: about %d tokens, %d reused", len(requests), tokens, reused)
