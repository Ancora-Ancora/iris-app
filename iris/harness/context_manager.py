"""Owner of the context of every request: rebuilds it from the Conversation, bounds it, measures it."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction

from iris.harness.compaction import (
    MAX_ACTION_LINE,
    action_line,
    groups,
    handoff_message,
    is_handoff,
    pending_request,
    references_in,
    render,
    split,
    summary_message,
    summary_request,
)
from iris.harness.context_archive import ContextArchive, split_lines
from iris.harness.now import date_line
from iris.harness.problems import one_line
from iris.harness.tokens import estimate, message_tokens, tools_tokens
from iris.harness.tool_turn import DENIED, Outcome
from iris.schemas.context import (
    ContextBudgetExceeded,
    ContextMeasures,
    ContextPolicy,
    Handoff,
    Message,
    RequestMeasure,
    as_provider_dict,
)
from iris.schemas.llm import LLMResponse, Usage
from iris.schemas.media import Content, ContentPart, text_of
from iris.schemas.run import AgentRun, Turn
from iris.schemas.text import is_blank
from iris.schemas.tools import RiskLevel

MAX_EXTRA = 5
EXCERPT_TOKENS = 200
# Stands for the reference while measuring, before anything is archived: longer than any in practice.
_LONGEST_REF = "arc-999999"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _KeptRun:
    request: Content  # dated, as it was sent
    run: AgentRun
    protected: bool


@dataclass(frozen=True)
class _Shortened:
    """What stands in the Context for the first `length` messages of the transcript."""

    length: int = 0
    messages: tuple[Message, ...] = ()
    request: int | None = None  # position in `messages` of the request in progress, when there


@dataclass(frozen=True)
class _Progress:
    """What the requests sent so far leave behind; replaced, never changed in place."""

    requests: tuple[RequestMeasure, ...] = ()
    previous: tuple[list[dict] | None, list[Message]] | None = None  # Tools and messages last sent
    shortened: _Shortened = _Shortened()
    tried: int | None = None  # transcript length at the last attempt to compact, whatever its result
    unsummarised: int | None = None  # transcript length at which a summary could last not be had
    compactions: int = 0
    restarts: int = 0
    summaries: Usage = Usage(0, 0)


class _NoSummary(Exception):
    """A summary cannot be had; the text goes to the log, so it never holds conversation text."""


class _RequestTooLarge(_NoSummary):
    """Nothing was asked: a smaller request may still be answered."""


def _warn_not_summarised(reason: _NoSummary) -> None:
    _log.warning("the conversation was not summarised: %s", reason)


def _dated(request: Content, at: datetime) -> Content:
    """The date goes before the words of the person, in the same part."""
    date = date_line(at)
    if isinstance(request, str):
        return f"{date}\n\n{request}"
    first, *rest = request
    if first.kind != "text":
        return [ContentPart("text", date), first, *rest]
    return [ContentPart("text", f"{date}\n\n{first.payload}"), *rest]


def _has_pending_call(run: AgentRun) -> bool:
    return any(len(turn.results) < len(turn.proposed_calls) for turn in run.turns)


def _short_line(text: str) -> str:
    line = one_line(text)
    return line if len(line) <= MAX_ACTION_LINE else line[: MAX_ACTION_LINE - 1] + "…"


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
        profile: Callable[[], str | None] | None = None,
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
        self._read_profile = profile
        self._profile: str | None = None  # as last read, for the request being built
        self._before: list[Message] = []  # of a Conversation taken up again
        self._runs_before: tuple[AgentRun, ...] = ()
        self._kept: list[_KeptRun] = []
        self._goal: str | None = None  # the open request as the person wrote it
        self._request: Content | None = None  # the same, dated
        self._tools: list[dict] | None = None
        self._progress = _Progress()
        self._progress_at_keep = self._progress
        # (reference, Excerpt) of each archived result, by run id, Turn and position of the call
        self._excerpts: dict[tuple[str, int, int], tuple[str, str]] = {}
        self._references: dict[str, tuple[str, ...]] = {}  # by text of each summary or Handoff written here
        self._handoffs: set[str] = set()  # the texts of the Handoffs among them

    def start(self, request: Content, *, at: datetime) -> None:
        """Open a request; a Run not kept is dropped, with its measures, compactions and Restarts."""
        self._goal = text_of(request)
        self._request = _dated(request, at)
        self._progress = self._progress_at_keep

    def change_system(self, system: str) -> None:
        """Replace the system text, first in every request from the next one on; not during a request.

        `risk` is asked at each build, so whoever was given answers for what is worn by then.
        """
        if self._request is not None:
            raise RuntimeError("change_system called with a request open")
        self._system = system

    def keep(self, run: AgentRun, *, protected: bool = False) -> None:
        """Add the finished Run of the open request to the Conversation and close the request."""
        if self._request is None:
            raise RuntimeError("keep called with no open request")
        if run.final_message is None or run.stop_reason is None:
            raise ValueError("only a finished run can be kept")
        self._kept.append(_KeptRun(self._request, run, protected))
        self._request = None
        shortened = self._progress.shortened
        if shortened.request is not None:
            messages = list(shortened.messages)
            messages[shortened.request] = replace(messages[shortened.request], pinned=protected)
            shortened = _Shortened(shortened.length, tuple(messages))
            self._progress = replace(self._progress, shortened=shortened)
        self._progress_at_keep = self._progress

    def drop(self) -> None:
        """Close the open request, if any, without keeping its Run: nothing of it stays, as in `start`."""
        self._request = None
        self._progress = self._progress_at_keep

    def conversation(self) -> list[Message]:
        """The finished Runs as the next request would hold them, without the head: what to save."""
        shortened = self._progress_at_keep.shortened
        return [*shortened.messages, *self._past()[shortened.length :]]

    def resume(self, messages: Sequence[Message], runs: Sequence[AgentRun]) -> None:
        """Go on from what `conversation` gave, with the Archive it was saved with; before any request.

        `runs` are all the Runs kept until then: a Restart tells what they did, also when the
        messages do not any more.
        """
        if self._kept or self._before or self._request is not None:
            raise RuntimeError("resume called on a conversation already started")
        self._before = list(messages)
        for message in self._before:
            if refs := references_in(message):
                self._references[text_of(message.content)] = refs
            if is_handoff(message):
                self._handoffs.add(text_of(message.content))
        self._runs_before = tuple(runs)
        archived: dict[str, list[str]] = {}
        for ref, text, _, _ in self._archive.entries():
            archived.setdefault(text, []).append(ref)
        for run in runs:
            for turn in run.turns:
                if self._protection(turn)[1]:
                    continue  # its results stayed whole
                for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
                    lines, _ = split_lines(Outcome(call, result).message["content"])
                    if refs := archived.get("\n".join(lines)):
                        # The first with that text, then the next; no Excerpt, the messages hold it.
                        self._excerpts[run.run_id, turn.index, position] = (refs.pop(0), "")

    def offer(self, tools: list[dict] | None) -> None:
        self._tools = tools

    @property
    def measures(self) -> ContextMeasures:
        progress = self._progress
        return ContextMeasures(
            progress.requests, progress.compactions, progress.restarts, progress.summaries
        )

    def build(self, run: AgentRun, extra: list | None = None) -> list[Message]:
        """The Context of the next request of the open Run.

        It may call the model, to compact the Conversation and then, still above the budget, to
        restart from a clean Context: at most once each for each length of the Conversation. With a
        call still waiting for its outcome it does neither.
        """
        if self._request is None:
            raise RuntimeError("build called with no open request")
        items = list(extra or [])
        if any(item.role != "user" for item in items):
            raise ValueError("extra items must have the role user")
        items = items[:MAX_EXTRA]
        self._refresh_profile()

        head = self._head()
        transcript, opening = self._transcript(self._request, run)
        pending = _has_pending_call(run)
        if pending:
            messages, request = self._standing(transcript, opening)
        else:
            messages, request = self._reduced(head, transcript, opening)
        needed = self._size(head + messages)
        if needed > self._policy.max_tokens:
            if pending:
                raise ContextBudgetExceeded(needed, self._policy.max_tokens)
            messages = self._restarted(self._goal, run, transcript, opening)[len(head) :]
            request = len(messages) - 1
            needed = self._size(head + messages)

        needed += sum(message_tokens(m) for m in items)
        while needed > self._policy.max_tokens:
            needed -= message_tokens(items.pop())
        messages = [*head, *messages[:request], *items, *messages[request:]]
        self._record(messages, needed)
        return messages

    def should_compact(self, messages: list[Message]) -> bool:
        """Whether the messages with the Tools offered exceed the share; a share of 1 is never exceeded."""
        if self._policy.compact_threshold >= 1:
            return False
        # The share as written: 0.29 * 100 is below 29 in binary floating point.
        limit = Fraction(str(self._policy.compact_threshold)) * self._policy.max_tokens
        return self._size(messages) > limit

    def compact(self, messages: list[Message]) -> list[Message]:
        """The messages with the older part archived and replaced by one summary.

        The same messages when there is nothing to replace or no summary can be had.
        """
        try:
            return self._compacted(messages)
        except _NoSummary as reason:
            _warn_not_summarised(reason)
            return messages

    def restart(self, goal: str, run: AgentRun) -> list[Message]:
        """A clean Context: head, Handoff, Protected messages, the request in progress.

        What it leaves behind is archived whole, and later requests go on from it. With no request
        open it opens one for `goal`, which stays open also when no clean Context can be had.
        Raises `ValueError` for a call still waiting for its outcome, before opening anything, and
        `ContextBudgetExceeded` when no clean Context can be had.
        """
        if _has_pending_call(run):
            raise ValueError("a call of the run still waits for its outcome")
        if self._request is None:
            self.start(goal, at=run.started_at)
        self._refresh_profile()
        return self._restarted(goal, run, *self._transcript(self._request, run))

    def _restarted(
        self, goal: str, run: AgentRun, transcript: list[Message], opening: int
    ) -> list[Message]:
        budget, length = self._policy.max_tokens, len(transcript)
        head, request = self._head(), transcript[opening]
        left, _ = self._standing(transcript, opening)
        protected = [
            m for group in groups(transcript) if any(m.pinned for m in group) for m in group
            if m is not request
        ]
        done, artifacts = self._actions(run)

        def clean(ref: str, pending: str | None) -> list[Message]:
            handoff = Handoff(goal, done, pending, artifacts, ref)
            message = handoff_message(handoff, goal_below=goal == self._goal)
            return [*head, message, *protected, request]

        whole, smallest = self._size(head + left), self._size(clean(_LONGEST_REF, None))
        # A Handoff and Protected messages alone are left only for a Handoff that makes them fit.
        nothing_to_leave = all(m.pinned or self._is_handoff(m) for m in left)
        if smallest > budget or (nothing_to_leave and whole <= budget):
            raise ContextBudgetExceeded(min(whole, smallest), budget)
        try:
            ref = self._archived(head + left)
        except _NoSummary as reason:
            _warn_not_summarised(reason)
            raise ContextBudgetExceeded(whole, budget) from reason

        messages = clean(ref, None)
        if self._size(messages) > budget:  # only with a reference longer still
            raise ContextBudgetExceeded(self._size(messages), budget)
        estimated = self._left_to_do(goal, left, length)
        if estimated is not None:
            if self._size(clean(ref, estimated)) <= budget:
                messages = clean(ref, estimated)
            else:
                reason = "the estimate of what is left does not fit the clean context"
                _warn_not_summarised(_NoSummary(reason))

        handoff = messages[len(head)].content
        self._references[handoff] = (ref,)
        self._handoffs.add(handoff)
        standing = tuple(messages[len(head) :])
        self._progress = replace(
            self._progress,
            shortened=_Shortened(length, standing, len(standing) - 1),
            restarts=self._progress.restarts + 1,
        )
        _log.warning(
            "restart: the conversation goes on from a clean context; "
            "details may now be only in the archive (%s)",
            ref,
        )
        return messages

    def _left_to_do(self, goal: str, messages: list[Message], length: int) -> str | None:
        """The model's estimate of what is left; not asked when a summary already failed here."""
        if self._complete is None or self._progress.unsummarised == length:
            return None
        request = pending_request(goal, messages, self._policy.max_tokens)
        try:
            if request is None:
                raise _RequestTooLarge("not even the newest message fits the request for what is left")
            return self._ask(request)
        except _NoSummary as reason:
            self._note_failure(reason, length)
            return None

    def _actions(self, run: AgentRun) -> tuple[list[str], list[str]]:
        """The lines of what was done and of what was produced, from every recorded outcome."""
        done: list[str] = []
        artifacts: list[str] = []
        for record in (*self._runs_before, *(kept.run for kept in self._kept), run):
            for turn in record.turns:
                for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
                    done.append(action_line(Outcome(call, result)))
                    archived = self._excerpts.get((record.run_id, turn.index, position))
                    if archived is not None:
                        artifacts.append(_short_line(f"- {archived[0]}: result of {call.name}"))
                    risk = self._risk(call.name) if self._risk is not None else None
                    if result.error is None and risk is not RiskLevel.READ_ONLY:
                        artifacts.append(_short_line(f"- {call.name}: {result.content}"))
        return done, artifacts

    def _is_handoff(self, message: Message) -> bool:
        return message.role == "user" and text_of(message.content) in self._handoffs

    def _compacted(self, messages: list[Message]) -> list[Message]:
        """The messages compacted, or the same when nothing can be replaced; may raise `_NoSummary`."""
        head, replaced, kept, recent = split(messages, self._policy.keep_recent)
        if self._complete is None or all(self._references_of(m) for m in replaced):
            return messages
        return [*head, self._summarise(replaced), *kept, *recent]

    def _summarise(self, replaced: list[Message]) -> Message:
        """Archive the messages, then ask for the summary that replaces them."""
        request = summary_request(replaced)
        self._check_size(request)
        ref = self._archived(replaced)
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

    def _check_size(self, request: list[Message]) -> None:
        needed, budget = sum(message_tokens(m) for m in request), self._policy.max_tokens
        if needed > budget:
            raise _RequestTooLarge(f"its request of about {needed} tokens exceeds the budget of {budget}")

    def _archived(self, messages: list[Message]) -> str:
        try:
            return self._archive.save(render(messages), "compacted")
        except Exception as error:
            raise _NoSummary(f"could not archive the original ({type(error).__name__})") from error

    def _note_failure(self, reason: _NoSummary, length: int) -> None:
        _warn_not_summarised(reason)
        if not isinstance(reason, _RequestTooLarge):
            self._progress = replace(self._progress, unsummarised=length)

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
        """The Archive references of a summary or Handoff written here; empty for any other message."""
        return self._references.get(text_of(message.content), ()) if message.role == "user" else ()

    def _head(self) -> list[Message]:
        texts = (self._system, *self._policy.always_include)
        head = [Message("system", text, pinned=True) for text in texts]
        # Not a system message: the model wrote it, from what the person said.
        return head if self._profile is None else [*head, Message("user", self._profile, pinned=True)]

    def _refresh_profile(self) -> None:
        """Read the Profile again: a Tool, or another program, may have changed it."""
        if self._read_profile is None:
            return
        try:
            self._profile = self._read_profile()
        except Exception as error:  # the request goes on with the Profile last read
            _log.warning("the profile could not be read: %s", type(error).__name__)

    def _size(self, messages: list[Message]) -> int:
        """Tokens of a request with these messages and the Tools offered."""
        tools = tools_tokens(self._tools) if self._tools else 0
        return tools + sum(message_tokens(m) for m in messages)

    def _standing(self, transcript: list[Message], opening: int) -> tuple[list[Message], int]:
        """The transcript with the shortened in place of its start, and where the request is."""
        shortened = self._progress.shortened
        messages = [*shortened.messages, *transcript[shortened.length :]]
        if shortened.request is not None:
            return messages, shortened.request
        return messages, opening + len(shortened.messages) - shortened.length

    def _reduced(
        self, head: list[Message], transcript: list[Message], opening: int
    ) -> tuple[list[Message], int]:
        """The messages after the head, compacted when due, and the position of the request in progress."""
        length = len(transcript)
        messages, opening = self._standing(transcript, opening)
        if length == self._progress.tried or not self.should_compact(head + messages):
            return messages, opening

        try:
            compacted = self._compacted(head + messages)[len(head) :]
        except _NoSummary as reason:
            self._note_failure(reason, length)
            compacted = messages
        self._progress = replace(self._progress, tried=length)
        if compacted == messages:
            return messages, opening
        request = messages[opening]  # pinned, so compaction keeps this very object
        opening = next(i for i, m in enumerate(compacted) if m is request)
        shortened = _Shortened(length, tuple(compacted), opening)
        self._progress = replace(self._progress, shortened=shortened)
        return compacted, opening

    def _transcript(self, request: Content, run: AgentRun) -> tuple[list[Message], int]:
        """Every message after the head, and the position of the request in progress.

        It only grows: later Turns and Runs add messages after those already there. The content of
        one may still change: a result whose archiving failed is whole, and archiving it is tried
        again at each build. What a shortened already holds stays as it was.
        """
        messages = self._past()
        opening = len(messages)
        messages.append(Message("user", request, pinned=True))
        messages += self._turn_messages(run.run_id, run.turns)
        return messages, opening

    def _past(self) -> list[Message]:
        """Every message after the head and before the open request."""
        messages = list(self._before)
        for kept in self._kept:
            messages.append(Message("user", kept.request, pinned=kept.protected))
            turns = kept.run.turns
            if turns and not turns[-1].results:  # the answer, or calls never handled
                turns = turns[:-1]
            messages += self._turn_messages(kept.run.run_id, turns)
            messages.append(Message("assistant", kept.run.final_message or ""))
        return messages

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
        # What the person decided on: a denial, or a yes whose call did what it said.
        decided = any(
            result.error == DENIED or (result.approved and result.error is None)
            for result in turn.results
        )
        done = [c.name for c, result in zip(turn.proposed_calls, turn.results) if result.error is None]
        if self._risk is None:
            return decided or bool(done), decided
        protected = decided or any(self._risk(name) is RiskLevel.CRITICAL for name in done)
        return protected, protected

    def _excerpt(self, run_id: str, turn: int, position: int, content: str) -> str | None:
        """The Excerpt replacing an oversized result, archiving it once; None to keep it whole."""
        key = (run_id, turn, position)
        if key in self._excerpts:
            return self._excerpts[key][1]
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
        excerpt = "\n".join([head, *notice, *shown])
        self._excerpts[key] = (ref, excerpt)
        return excerpt

    def _record(self, messages: list[Message], tokens: int) -> None:
        # As they are sent: whether a message is pinned is not. An image is told by its name.
        sent = [replace(m, pinned=False) for m in messages]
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
