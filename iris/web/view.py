"""What the page shows of a live Conversation, in Italian: pure functions of its state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from iris.harness.tool_turn import Outcome
from iris.live_conversation import ConversationState, Exchange, Fault, Limits
from iris.schemas.context import BUDGET_EXCEEDED
from iris.schemas.run import StopReason, Turn
from iris.schemas.text import is_blank, visible_only
from iris.web import texts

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


def _detail(tool: str, content: str) -> str | None:
    """The useful part of a successful outcome."""
    data = _json(content)
    if tool == "search_web":
        results = _field(data, "results")
        if not isinstance(results, list):
            return None
        titles = [t for r in results if (t := _text(_field(r, "title")))]
        return "\n".join(titles) if titles else texts.NO_RESULTS
    if tool == "save_note":
        return _text(_field(data, "content"))
    if tool == "set_reminder":
        moment = _moment(_field(data, "due_at"))
        parts = [_text(_field(data, "text")), texts.date_text(moment) if moment else None]
        return ", ".join(p for p in parts if p) or None
    if tool == "recall":
        return texts.NO_MEMORIES if data == [] else None
    return None


def _read(turn: Turn, position: int, outcome: Outcome, exchange: Exchange) -> Step:
    call, status = outcome.call, outcome.status
    arguments = _json(call.arguments)
    query = name = None
    if call.name == "search_web":
        query = _text(_field(arguments, "query"))
    elif call.name == "send_message":
        sent = next((u for u in exchange.unsent if (u.turn, u.position) == (turn.index, position)), None)
        name = sent.name if sent else (_text(_field(arguments, "to")) if status == "done" else None)
    text = texts.step_text(call.name, status, query=query, name=name)
    if status == "done":
        detail = _detail(call.name, outcome.result.content)
    else:
        detail = _text(outcome.result.error) if status == "failed" else None
    return Step(call.name, status, text, detail)


def read_steps(exchange: Exchange) -> tuple[Step, ...]:
    """The steps of a request in order; calls with no outcome yet are not steps.

    Calls and outcomes are matched by position in their Turn, never by call id.
    """
    steps = []
    for turn in exchange.turns:
        for position, (call, result) in enumerate(zip(turn.proposed_calls, turn.results)):
            steps.append(_read(turn, position, Outcome(call, result), exchange))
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
    if last is None or final != last or is_blank(final):
        return None
    return final


def _outcome(exchange: Exchange, limits: Limits, has_steps: bool) -> tuple[str | None, str, str | None]:
    """(stopped, answer, details) of an ended exchange."""
    failure, run = exchange.failure, exchange.run
    if failure is not None:
        answer = texts.ANSWER_ACCESS if failure.fault is Fault.ACCESS else texts.ANSWER_UNEXPECTED
        return texts.STOPPED, answer, failure.detail
    assert run is not None
    detail = run.stop_detail
    if run.stop_reason in _LIMIT_UNITS:
        unit = _LIMIT_UNITS[run.stop_reason]
        value = {"turns": limits.turns, "seconds": limits.seconds, "tokens": limits.tokens}[unit]
        return texts.STOPPED, texts.limit_answer(unit, value), None
    if run.stop_reason is StopReason.ERROR:
        if (detail or "").startswith(BUDGET_EXCEEDED):
            return texts.STOPPED, texts.ANSWER_BUDGET, detail
        last = run.turns[-1] if run.turns else None
        if last is not None and not last.proposed_calls and last.finish_reason != "stop":
            written = last.message if last.message and not is_blank(last.message) else None
            return texts.STOPPED_INCOMPLETE, written or texts.ANSWER_CUT_SHORT, detail
        return texts.STOPPED, texts.ANSWER_NO_MODEL, detail
    written = _model_text(exchange)
    if written is not None:
        return None, written, None
    return None, texts.ANSWER_NO_TEXT_STEPS if has_steps else texts.ANSWER_NO_TEXT, None


def _exchange(exchange: Exchange, limits: Limits) -> dict:
    steps = read_steps(exchange)
    stopped = answer = details = None
    if exchange.ended:
        stopped, answer, details = _outcome(exchange, limits, bool(steps))
    return {
        "request": visible_only(exchange.request),
        "kept": exchange.protected,
        "notice": _notice(exchange),
        "steps": [
            {"status": s.status, "text": visible_only(s.text), "detail": _clean(s.detail)}
            for s in steps
        ],
        "steps_title": _clean(_title(steps)),
        "unsent": [
            {
                "name": visible_only(u.name),
                "channel": visible_only(u.channel),
                "address": visible_only(u.address),
                "text": visible_only(u.text),
            }
            for u in exchange.unsent
        ],
        "stopped": stopped,
        "answer": _clean(answer),
        "details": _clean(details),
        "ended": exchange.ended,
    }


def page(state: ConversationState) -> dict:
    """The whole Conversation as the page shows it, JSON-ready."""
    return {
        "id": state.id,
        "working": state.working,
        "exchanges": [_exchange(e, state.limits) for e in state.exchanges],
    }
