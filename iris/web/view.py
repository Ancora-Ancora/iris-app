"""What the page shows of a live Conversation, in Italian: pure functions of its state."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

from iris.config import ConfigError, Settings
from iris.exchange import Answer, Asked, Exchange, Fault, Limits
from iris.files import ATTACHMENTS
from iris.harness.budget import is_spending_limit
from iris.harness.tool_turn import Outcome
from iris.live_conversation import ConversationState, Earlier, Known
from iris.modes import Mode
from iris.rag.citations import Found, check, found_segments
from iris.rag.documents import Indexed
from iris.rag.index import EmbeddingMismatch
from iris.real.pages import web_pages
from iris.runtime.reports import SIMULATED, Report
from iris.runtime.telemetry import shortened
from iris.schemas.context import BUDGET_EXCEEDED
from iris.schemas.llm import ToolCall
from iris.schemas.media import ExtractMode
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.text import is_blank, visible_only
from iris.tools import documents, load_skill
from iris.verification.goal import without_marker
from iris.web import texts
from iris.workspace.workspace import Listing

_LIMIT_UNITS = {
    StopReason.MAX_TURNS: "turns",
    StopReason.MAX_TIME: "seconds",
    StopReason.MAX_COST: "tokens",
}


@dataclass(frozen=True)
class Step:
    """One call with its known outcome, read for a person; texts are not yet cleaned."""

    tool: str
    status: str  # done, denied or failed
    text: str
    detail: str | None
    item: tuple[str, str | None] | None = None  # (title, text) for the list of a view
    key: tuple[int, int] | None = None  # (turn index, position in its Turn)
    document: str | None = None  # the path of the one it created


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None


def _field(data: Any, key: str) -> Any:
    return data.get(key) if isinstance(data, dict) else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and not is_blank(value) else None


def _moment(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _changes(patch: Any) -> str | None:
    """What a change of the Profile added or replaced, one entry a line."""
    lines = []
    for field in ("preferences", "known_people"):
        pairs = _field(patch, field)
        lines += [f"{name}: {value}" for name, value in pairs.items()] if isinstance(pairs, dict) else []
    facts = _field(patch, "stable_facts")
    lines += [fact for fact in facts if _text(fact)] if isinstance(facts, list) else []
    return "\n".join(lines) or None


def _detail(tool: str, content: str) -> str | None:
    """The useful part of a successful outcome."""
    data = _json(content)
    if tool == "search_web":
        results = _field(data, "results")
        if not isinstance(results, list):
            return None
        titles = [t for r in results if (t := _text(_field(r, "title")))]
        return "\n".join(titles) if titles else texts.NO_RESULTS
    if tool == "search_docs":
        found = _field(data, "segments")
        if not isinstance(found, list):
            return None
        names = dict.fromkeys(t for s in found if (t := _text(_field(s, "source"))))
        return "\n".join(names) or texts.NO_DOCUMENTS
    if tool == "read_document":
        read = _field(data, "pages")
        return texts.pages_read(len(read), _field(data, "mode") == "visual") if isinstance(read, list) else None
    if tool == "save_note":
        return _text(_field(data, "content"))
    if tool == "set_reminder":
        moment = _moment(_field(data, "due_at"))
        parts = [_text(_field(data, "text")), texts.date_text(moment) if moment else None]
        return ", ".join(p for p in parts if p) or None
    if tool == "recall":
        if data == []:
            return texts.NO_MEMORIES
        found = data if isinstance(data, list) else []
        return "\n".join(t for m in found if (t := _text(_field(m, "content")))) or None
    if tool == "remember":
        return _text(_field(data, "content"))
    if tool == "update_profile":
        return _changes(_field(data, "updated"))
    return None


def _first_line(content: str | None, fallback: str) -> tuple[str, str | None]:
    if content is None:
        return fallback, None
    first, _, rest = content.strip().partition("\n")
    return first.strip() or fallback, rest.strip() or None


def _item(tool: str, status: str, text: str, detail: str | None, arguments: Any, content: str, name: str | None,
          asked_text: str | None) -> tuple[str, str | None] | None:
    """What a view lists for a step: its own item when done, else what was not done."""
    if status == "done":
        data = _json(content)
        if tool == "save_note":
            return _first_line(_text(_field(data, "content")), text)
        if tool == "set_reminder":
            moment = _moment(_field(data, "due_at"))
            return _text(_field(data, "text")) or text, texts.date_text(moment) if moment else None
        if tool == "send_message":
            return name or text, _text(_field(arguments, "text"))
        return None
    if tool == "send_message" and (status == "denied" or (status == "failed" and name)):
        return texts.message_to(name), asked_text if status == "denied" else detail
    return text, detail


def _fact(asked: Asked, key: str) -> str:
    return dict(asked.shown.facts)[key]


def _is_message(asked: Asked) -> bool:
    """Any other question, or a saved one that lacks a fact, is not drawn."""
    return asked.shown.action == "send_message" and {"name", "channel", "address"} <= dict(asked.shown.facts).keys()


def _read(turn: int, position: int, outcome: Outcome, exchange: Exchange) -> Step:
    call, status = outcome.call, outcome.status
    arguments = _json(call.arguments)
    query = name = asked_text = file = document = skill = None
    if call.name == load_skill.NAME:
        skill = _text(_field(arguments, "name"))
    elif call.name in ("search_web", "search_docs"):
        query = _text(_field(arguments, "query"))
    elif call.name == "read_document":
        file = (_text(_field(arguments, "path")) or "").removeprefix(f"{ATTACHMENTS}/") or None
    elif call.name == documents.NAME and status == "done":
        file = document = _text(outcome.result.content)
    elif call.name == "send_message":
        messages = filter(_is_message, exchange.asked)
        asked = next((a for a in messages if (a.turn, a.position) == (turn, position)), None)
        name = _fact(asked, "name") if asked else (_text(_field(arguments, "to")) if status == "done" else None)
        asked_text = asked.shown.text if asked else None
    text = texts.step_text(call.name, status, query=query, name=name, file=file, skill=skill)
    if status == "done":
        detail = _detail(call.name, outcome.result.content)
    else:
        detail = _text(outcome.result.error) if status == "failed" else None
    item = _item(call.name, status, text, detail, arguments, outcome.result.content, name, asked_text)
    return Step(call.name, status, text, detail, item, (turn, position), document)


def read_steps(exchange: Exchange) -> tuple[Step, ...]:
    """The steps of a request in order; calls with no outcome yet are not steps.

    Calls and outcomes are matched by position in their Turn, never by call id.
    """
    steps = []
    for turn in exchange.turns:
        for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
            steps.append(_read(turn.index, position, Outcome(call, result), exchange))
    current = len(exchange.turns) + 1
    for position, outcome in enumerate(exchange.current):
        steps.append(_read(current, position, outcome, exchange))
    return tuple(steps)


def _clean(text: str | None) -> str | None:
    return None if text is None else visible_only(text)


def _title(steps: tuple[Step, ...]) -> str | None:
    if not steps:
        return None
    if len(steps) == 1:
        return steps[0].text
    return texts.steps_title(len(steps), sum(s.status != "done" for s in steps))


def _notice(exchange: Exchange) -> str | None:
    if exchange.restarted:
        return texts.NOTICE_RESTARTED
    return texts.NOTICE_COMPACTED if exchange.compacted else None


def _model_text(exchange: Exchange) -> str | None:
    """What the model wrote as the answer, when it was the model that wrote it."""
    run = exchange.run
    if run is None or not run.turns:
        return None
    last = run.turns[-1].message
    final = run.final_message
    if last is None or final != last or is_blank(shown := without_marker(final)):
        return None
    return shown


def _cut_short(run: AgentRun) -> bool:
    """Whether the last thing the model gave is an incomplete answer."""
    last = run.turns[-1] if run.turns else None
    return last is not None and not last.proposed_calls and last.finish_reason != "stop"


def _outcome(exchange: Exchange, limits: Limits, has_steps: bool) -> tuple[str | None, str, str | None]:
    """(stopped, answer, details) of an ended exchange."""
    failure, run = exchange.failure, exchange.run
    if failure is not None:
        answer = texts.ANSWER_ACCESS if failure.fault is Fault.ACCESS else texts.ANSWER_UNEXPECTED
        return texts.STOPPED, answer, failure.detail
    assert run is not None
    detail = run.stop_detail
    if run.stop_reason is StopReason.MAX_COST and is_spending_limit(detail):
        return texts.STOPPED, texts.ANSWER_SPENT, detail
    if run.stop_reason in _LIMIT_UNITS:
        unit = _LIMIT_UNITS[run.stop_reason]
        value = {"turns": limits.turns, "seconds": limits.seconds, "tokens": limits.tokens}[unit]
        return texts.STOPPED, texts.limit_answer(unit, value), None
    if run.stop_reason is StopReason.ERROR and (detail or "").startswith(BUDGET_EXCEEDED):
        return texts.STOPPED, texts.ANSWER_BUDGET, detail
    if run.stop_reason in (StopReason.ERROR, StopReason.DENIED) and _cut_short(run):
        cut_short = texts.ANSWER_CUT_SHORT_STEPS if has_steps else texts.ANSWER_CUT_SHORT
        return texts.STOPPED_INCOMPLETE, _text(without_marker(run.turns[-1].message or "")) or cut_short, detail
    if run.stop_reason is StopReason.ERROR:
        return texts.STOPPED, texts.ANSWER_NO_MODEL, detail
    if run.stop_reason is StopReason.DENIED and run.turns[-1].results:
        # The denied Turn is the last one: the final request failed, or a limit left no room for it.
        return texts.STOPPED, texts.ANSWER_NOT_AFTER_DENIAL, detail
    written = _model_text(exchange)
    if written is not None:
        return None, written, None
    return None, texts.ANSWER_NO_TEXT_STEPS if has_steps else texts.ANSWER_NO_TEXT, None


def _message(asked: Asked, step: Step | None) -> dict:
    """A message put to the person with its outcome; the box texts are the page's."""
    outcome, title, why, details = "waiting", None, None, None
    if asked.answer is Answer.NO:
        outcome, title, why = "denied", texts.MESSAGE_NOT_SENT, texts.NOT_SENT_BY_CHOICE
    elif asked.answer is Answer.YES:
        if step is None:  # approved, and what the send came to is not known yet
            outcome, title = "sending", texts.MESSAGE_SENDING
        elif step.status == "done":
            outcome, title = "sent", texts.MESSAGE_SENT
        else:
            outcome, title, why = "failed", texts.MESSAGE_NOT_SENT, texts.SEND_FAILED
            details = _clean(step.detail)
    return {
        "number": asked.number,
        "outcome": outcome,
        "title": title,
        "why": why,
        "name": visible_only(_fact(asked, "name")),
        "channel": visible_only(_fact(asked, "channel")),
        "address": visible_only(_fact(asked, "address")),
        "text": visible_only(asked.shown.text or ""),
        "details": details,
    }


def _sources(answer: str | None, found: Found) -> list[dict]:
    """The Citations of an answer; one that does not hold has no origin."""
    return [
        {
            "title": texts.NOT_VERIFIED
            if one.citation is None
            else visible_only(texts.source_title(one.citation.source_ref, one.date, one.page, one.seen)),
            "quoted": visible_only(one.quoted),
            "holds": one.citation is not None,
            "columns": _clean(texts.columns(one.headings)),
        }
        for one in check(answer or "", found)
    ]


def _documents(steps: tuple[Step, ...], there: Callable[[str], bool]) -> list[dict]:
    """The Created documents of a request, once each; `path` is for the address, never to be shown."""
    paths = dict.fromkeys(s.document for s in steps if s.document is not None)
    return [{"name": visible_only(path), "path": path, "there": there(path)} for path in paths]


def _exchanges(state: ConversationState, there: Callable[[str], bool]) -> list[dict]:
    """Each with its Citations checked on what the Conversation had found by then."""
    shown, found, before = [], {}, None
    for exchange in state.exchanges:
        if exchange.run is not None:
            for name, segments in found_segments([exchange.run]).items():
                found.setdefault(name, set()).update(segments)
        changed = before and exchange.mode and before != exchange.mode
        shown.append({
            **_exchange(exchange, exchange.limits or state.limits, found, there),
            "mode_changed": visible_only(texts.mode_name(exchange.mode)) if changed else None,
        })
        before = exchange.mode
    return shown


def _exchange(exchange: Exchange, limits: Limits, found: Found, there: Callable[[str], bool]) -> dict:
    steps = read_steps(exchange)
    by_key = {s.key: s for s in steps if s.tool == "send_message"}
    stopped = answer = details = None
    if exchange.ended:
        stopped, answer, details = _outcome(exchange, limits, bool(steps))
    return {
        "request": visible_only(exchange.request),
        "attachments": [visible_only(name) for name in exchange.attachments],
        "kept": exchange.protected and exchange.failure is None,  # a failed request is never kept
        "notice": _notice(exchange),
        "steps": [
            {"status": s.status, "text": visible_only(s.text), "detail": _clean(s.detail)}
            for s in steps
        ],
        "steps_title": _clean(_title(steps)),
        "messages": [_message(a, by_key.get((a.turn, a.position))) for a in exchange.asked if _is_message(a)],
        "stopped": stopped,
        "answer": _clean(answer),
        "documents": _documents(steps, there),
        "sources": _sources(answer if exchange.run is not None else None, found),
        "pages": [
            {"title": p.title, "site": p.site, "url": p.url}
            for p in (web_pages(exchange.turns) if answer else ())
        ],
        "details": _clean(details),
        "ended": exchange.ended,
    }


def _entry(step: Step, position: int) -> dict:
    title, text = step.item or (step.text, step.detail)
    return {"title": visible_only(title), "text": _clean(text), "exchange": position}


_DONE_IN = {
    "send_message": ("outbox", "sent"),
    "set_reminder": ("records", "reminders"),
    "save_note": ("records", "notes"),
}


def _came_of(state: ConversationState) -> dict[str, dict[str, list[dict]]]:
    """What came of the Conversation, by the view that lists it: the Records and the Outbox.

    A call of any other Tool is told by the steps of its request alone.
    """
    views: dict[str, dict[str, list[dict]]] = {
        "records": {"reminders": [], "notes": [], "missed": []},
        "outbox": {"sent": [], "missed": []},
    }
    for position, exchange in enumerate(state.exchanges):
        steps = read_steps(exchange)
        put_to_the_person = {(asked.turn, asked.position) for asked in exchange.asked}
        for index, step in enumerate(steps):
            if step.tool not in _DONE_IN:
                continue
            view, done = _DONE_IN[step.tool]
            if step.status == "done":
                views[view][done].append(_entry(step, position))
                continue
            later_done = any(s.tool == step.tool and s.status == "done" for s in steps[index + 1 :])
            # Each message put to the person was a decision of its own: a later one does not put it right.
            if step.status == "denied" or step.key in put_to_the_person or not later_done:
                views[view]["missed"].append(_entry(step, position))
    return views


def _still(title: str, text: str | None = None) -> dict:
    """An item of a view that leads to no request."""
    return {"title": visible_only(title), "text": _clean(text), "exchange": None}


def _earlier(earlier: Earlier) -> dict[str, list[dict]]:
    """What was kept before the Conversation, by view; the last written first, reminders by date."""
    reminders = [_still(r.text, texts.date_text(r.due_at)) for r in earlier.reminders]
    notes = []
    for note in reversed(earlier.notes):
        title, rest = _first_line(note.content, note.content)
        notes.append(_still(title, rest or texts.date_text(note.created_at)))
    return {
        "records": [*reminders, *notes],
        "outbox": [_still(m.name, m.text) for m in reversed(earlier.messages)],
    }


def _memory(known: Known | None) -> dict:
    profile = known.profile if known is not None else None
    lists: dict[str, list[dict]] = {"preferences": [], "people": [], "facts": [], "memories": []}
    if profile is not None:
        lists = {
            "preferences": [_still(name, value) for name, value in profile.preferences.items()],
            "people": [_still(name, value) for name, value in profile.known_people.items()],
            "facts": [_still(fact) for fact in profile.stable_facts],
            "memories": [
                _still(e.content, texts.memory_text(e.kind, e.created_at)) for e in known.memories
            ],
        }
    return {"readable": known is None or profile is not None, **lists}


def _knowledge(indexed: Indexed) -> dict:
    match indexed.problem:
        case None:
            problem = None
        case EmbeddingMismatch():
            problem = texts.INDEX_OF_ANOTHER_MODEL
        case ConfigError():
            problem = texts.INDEX_WITHOUT_KEY
        case _:
            problem = texts.INDEX_UNREADABLE
    listed = [_still(d.source_ref, texts.document_text(d.date, d.segments)) for d in indexed.documents]
    return {"documents": listed, "problem": problem}


def _files(folder: Path | None, listing: Listing | None, now: datetime) -> dict:
    files = [] if listing is None else listing.files
    problem = None
    if listing is None:
        problem = None if folder is None else texts.FILES_UNREADABLE
    elif listing.partial:
        problem = texts.FILES_PARTLY_READ
    return {
        "folder": None if folder is None else visible_only(str(folder)),
        "list": [
            {
                "name": visible_only(file.path),
                "path": file.path,
                "text": visible_only(texts.file_text(file.path, file.size, file.modified, now)),
            }
            for file in files
        ],
        "more": listing is not None and listing.total > len(files),
        "problem": problem,
    }


def _saved(state: ConversationState, known: Known | None) -> list[dict] | None:
    """The saved Conversations but for the open one; None when they cannot be read."""
    if known is None:
        return []
    if known.profile is None:
        return None
    return [
        {"id": s.session_id, "title": visible_only(s.title), "date": texts.date_text(s.updated_at)}
        for s in known.saved
        if s.session_id != state.id
    ]


def _runs(known: Known | None) -> dict:
    """The latest Runs, one line each, and the last seven days."""
    if known is None or known.week is None:
        return {"readable": known is None or known.runs_readable, "week": None, "list": []}
    return {
        "readable": True,
        "week": texts.week(known.week) if known.runs else None,
        "list": [
            {
                "id": run.run_id,
                "title": visible_only(shortened(run.request or run.run_id)),
                "when": texts.date_text(run.ended_at),
                "more": ", ".join(
                    [
                        texts.RUN_ENDS[run.stop_reason],
                        texts.turns(run.turns),
                        texts.tokens(run.input_tokens + run.output_tokens),
                        texts.duration(run.seconds),
                        texts.cost(run.cost),
                    ]
                ),
            }
            for run in known.runs
        ],
    }


def trace(run: AgentRun) -> dict:
    """A recorded Run Turn by Turn, as the page shows it when opened."""
    return {
        "turns": [
            {
                "title": texts.turn_title(turn.index, turn.usage.input_tokens + turn.usage.output_tokens),
                "message": _clean(turn.message),
                "calls": [
                    {
                        "name": visible_only(call.name),
                        "arguments": visible_only(call.arguments),
                        "status": texts.STATUS_LINES[outcome.status] if outcome else None,
                        "outcome": visible_only(outcome.message["content"]) if outcome else None,
                    }
                    for call, outcome in _with_outcomes(turn)
                ],
            }
            for turn in run.turns
        ],
        "stop": None if run.stop_reason is StopReason.COMPLETED else texts.run_stop(run.stop_reason, _clean(run.stop_detail)),
    }


def report_list(found: list[tuple[str, Report]]) -> list[dict]:
    """The reports of the evaluation suite, one line each."""
    return [
        {
            "id": name,
            "title": texts.report_title(report.passed, report.total, report.complete),
            "when": texts.date_text(report.at),
            "more": ", ".join(
                [
                    texts.model(None if report.model == SIMULATED else visible_only(report.model)),
                    texts.tokens(report.input_tokens + report.output_tokens),
                    texts.duration(report.seconds),
                ]
            ),
        }
        for name, report in found
    ]


def report_cases(report: Report) -> dict:
    return {
        "cases": [
            {
                "title": visible_only(result.case_id),
                "outcome": texts.case_outcome(result.passed, result.score, result.result_passed, result.path_passed),
                "notes": [visible_only(note) for note in result.notes],
            }
            for result in (attempt.result for attempt in report.attempts)
        ]
    }


def _with_outcomes(turn: Turn) -> list[tuple[ToolCall, Outcome | None]]:
    """Each call with what became of it; None for one that was never handled."""
    outcomes = [Outcome(call, result) for call, result in zip(turn.proposed_calls, turn.results)]
    return list(zip_longest(turn.proposed_calls, outcomes))


def _pending_and_waiting(state: ConversationState) -> tuple[dict | None, list[dict]]:
    """The Pending call for the thread, and the list of what waits for the person."""
    asked = state.pending
    if asked is None or not _is_message(asked):
        return None, []
    exchange = len(state.exchanges) - 1
    recipient = _fact(asked, "name")
    name = visible_only(recipient)
    words = name.split()
    button = texts.send_button(words[0] if words else None)
    return (
        {"number": asked.number, "name": name, "button": button},
        [
            {
                "title": visible_only(texts.message_to(recipient)),
                "text": visible_only(asked.shown.text or ""),
                "exchange": exchange,
            }
        ],
    )


def _card(name: str, mode: Mode | ConfigError, in_use: bool, own_identity: bool) -> dict:
    card = {"key": name, "name": visible_only(texts.mode_name(name)), "in_use": in_use}
    if isinstance(mode, ConfigError):
        return {**card, "manner": None, "skills": [], "problem": visible_only(texts.mode_unusable(str(mode)))}
    skills = [
        {
            "name": visible_only(texts.skill_name(skill.name)),
            "text": visible_only(texts.SKILL_LINES.get(skill.name, skill.description)),
        }
        for skill in mode.skills
    ]
    # A configured Identity replaces that of every Mode, so our words would tell of one not in use.
    manner = mode.identity_label if own_identity else texts.MODE_MANNERS.get(name, mode.identity_label)
    return {**card, "manner": visible_only(manner), "skills": skills, "problem": None}


def settings_of(mode: Mode, modes: Mapping[str, Mode | ConfigError], settings: Settings) -> dict:
    """What `Impostazioni` shows: `mode` is the one in use, `modes` those of the files now."""
    ours = list(texts.MODE_NAMES)
    # The one in use is told as it is held, also when its file is gone or broken meanwhile.
    every = {**modes, mode.name: mode}
    order = sorted(every, key=lambda n: (n != mode.name, ours.index(n) if n in ours else len(ours), n))
    return {
        "mode": visible_only(texts.mode_name(mode.name)),
        "cards": [
            _card(name, every[name], name == mode.name, settings.identity_path is not None) for name in order
        ],
        "lasting": texts.lasting(None if settings.mode is None else visible_only(texts.mode_name(settings.mode))),
        "tables": texts.tables_reading(settings.ruled_tables is ExtractMode.VISUAL),
    }


def page(
    state: ConversationState,
    known: Known | None = None,
    *,
    folder: Path | None = None,
    listing: Listing | None = None,
    there: Callable[[str], bool] = lambda path: False,
    now: datetime | None = None,
) -> dict:
    """The whole Conversation, and what IRIS knows of the person, as the page shows them, JSON-ready.

    `folder` is that of the Workspace, None without one, and `listing` its files, None when they could
    not be read; `there` says whether a file is still at a path of it.
    """
    views, earlier = _came_of(state), _earlier(state.earlier)
    pending, waiting = _pending_and_waiting(state)
    return {
        "id": state.id,
        "working": state.working,
        "unsaved": state.unsaved,
        "kept": state.kept,
        "exchanges": _exchanges(state, there),
        "saved": _saved(state, known),
        "pending": pending,
        "waiting": waiting,
        "records": {**views["records"], "earlier": earlier["records"]},
        "outbox": {**views["outbox"], "earlier": earlier["outbox"]},
        "memory": _memory(known),
        "knowledge": _knowledge(Indexed() if known is None else known.indexed),
        "files": _files(folder, listing, now or datetime.now().astimezone()),
        "runs": _runs(known),
    }
