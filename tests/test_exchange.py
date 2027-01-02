from dataclasses import replace
from datetime import datetime, timezone

import pytest

from iris.exchange import Answer, Asked, Exchange, Failure, Fault, Limits, exchanges_as_text, read_exchanges, title_of
from iris.harness.database import DatabaseError
from iris.live_conversation import ConversationState
from iris.schemas.effect import Shown
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult
from iris.web.view import page

AT = datetime(2026, 12, 23, 10, tzinfo=timezone.utc)
TURN = Turn(1, [ToolCall("c", "x", "{")], [ToolResult("c", "", "DENIED")], None, Usage(1, 2), "tool_calls")
RUN = AgentRun("r", [TURN], "Fine\ud800", StopReason.MAX_TURNS, Usage(1, 2), AT, AT, "3 turns")
FACTS = (("name", "Marta"), ("channel", "mail"), ("address", "m@example.com"))
ASKED = Asked(4, 1, 0, Shown("send_message", FACTS, "Ciao"), Answer.NO)


def test_what_the_person_saw_comes_back_the_same():
    exchanges = (Exchange("è\na", True, (TURN,), RUN, compacted=True, asked=(ASKED,), limits=Limits(3, None, 9)),)
    text = exchanges_as_text(exchanges).replace("\ud800", "?")  # as the file does
    assert read_exchanges(text) == (replace(exchanges[0], run=replace(RUN, final_message="Fine?")),)


def test_a_request_without_a_run_is_left_out():
    failed = Exchange("a", failure=Failure(Fault.UNEXPECTED, "x"))
    assert read_exchanges(exchanges_as_text([failed, Exchange("b")])) == () == read_exchanges(None)


def test_a_record_saved_before_the_modes_opens_with_none():
    text = (
        '[{"request": "Ciao", "protected": false, "turns": [], "run": null, "failure": null, "compacted": false,'
        ' "restarted": false, "asked": [], "current": [], "limits": null, "attachments": []}]'
    )
    (found,) = read_exchanges(text)
    assert (found.request, found.mode) == ("Ciao", None)


def test_each_request_comes_back_with_its_mode():
    exchanges = (Exchange("a", run=RUN, mode="personal"), Exchange("b", run=RUN, mode="professional"))
    text = exchanges_as_text(exchanges).replace("\ud800", "?")
    assert [e.mode for e in read_exchanges(text)] == ["personal", "professional"]


def saved_on_6b04936(number, request, answered, result, stop_reason, said):
    """One exchange as `exchanges_as_text` of 6b04936 wrote it, when only messages were asked about."""
    called = (
        '{"id": "c%d", "name": "send_message", "arguments": "{\\"to\\": \\"marta\\", \\"text\\": \\"Arrivo alle 8\\"}"}'
    ) % number
    turns = (
        '[{"index": 1, "proposed_calls": [%s], "results": [%s], "message": null,'
        ' "usage": {"input_tokens": 10, "output_tokens": 5}, "finish_reason": "tool_calls"},'
        ' {"index": 2, "proposed_calls": [], "results": [], "message": "%s",'
        ' "usage": {"input_tokens": 10, "output_tokens": 5}, "finish_reason": "stop"}]'
    ) % (called, result, said)
    return (
        '{"request": "%s", "protected": false, "turns": %s, "run": {"run_id": "r%d", "turns": %s,'
        ' "final_message": "%s", "stop_reason": "%s", "usage": {"input_tokens": 20, "output_tokens": 10},'
        ' "started_at": "2026-12-31T17:38:23Z", "ended_at": "2026-12-31T17:38:23Z", "stop_detail": null},'
        ' "failure": null, "compacted": false, "restarted": false, "asked": [{"number": %d, "turn": 1,'
        ' "position": 0, "name": "Marta Rossi", "channel": "telegram", "address": "@marta_rossi",'
        ' "text": "Arrivo alle 8", "answer": "%s"}], "current": [], "limits": {"turns": 8, "seconds": null,'
        ' "tokens": null}, "attachments": [], "mode": "personal"}'
    ) % (request, turns, number, turns, said, stop_reason, number, answered)


def test_messages_saved_before_the_files_open_as_they_were():
    sent = saved_on_6b04936(
        1, "Avvisa Marta", "yes", '{"call_id": "c1", "content": "{}", "error": null}', "completed", "Inviato."
    )
    denied = saved_on_6b04936(
        2, "Ancora", "no", '{"call_id": "c2", "content": "", "error": "DENIED"}', "denied", "Non inviato."
    )
    exchanges = read_exchanges(f"[{sent}, {denied}]")
    facts = (("name", "Marta Rossi"), ("channel", "telegram"), ("address", "@marta_rossi"))
    shown = Shown("send_message", facts, "Arrivo alle 8")
    assert [e.asked for e in exchanges] == [
        (Asked(1, 1, 0, shown, Answer.YES),),
        (Asked(2, 1, 0, shown, Answer.NO),),
    ]
    view = page(ConversationState("s", False, Limits(8, None, None), exchanges))
    messages = [m for e in view["exchanges"] for m in e["asked"]]
    assert [(m["outcome"], [f["value"] for f in m["facts"]], m["text"]) for m in messages] == [
        (outcome, ["Marta Rossi", "telegram, @marta_rossi"], "Arrivo alle 8") for outcome in ("done", "denied")
    ]


def test_a_question_saved_without_what_was_shown_cannot_be_read():
    record = saved_on_6b04936(1, "a", "no", '{"call_id": "c1", "content": "", "error": "DENIED"}', "denied", "No.")
    with pytest.raises(DatabaseError):
        read_exchanges("[%s]" % record.replace('"address": "@marta_rossi", ', ""))


@pytest.mark.parametrize("missing", ["name", "channel", "address"])
def test_a_saved_question_on_a_message_that_lacks_a_fact_is_drawn_with_what_it_has(missing):
    sent = ToolCall("c", "send_message", '{"to": "marta", "text": "Ciao"}')
    turn = Turn(1, [sent], [ToolResult("c", "", "DENIED")], None, Usage(1, 2), "tool_calls")
    shown = Shown("send_message", tuple(f for f in FACTS if f[0] != missing), "Ciao")
    run = replace(RUN, turns=[turn], final_message="No.")
    exchange = Exchange("r", turns=(turn,), run=run, asked=(Asked(1, 1, 0, shown, Answer.NO),))
    saved = read_exchanges(exchanges_as_text([exchange]))
    (view,) = page(ConversationState("s", False, Limits(8, None, None), saved))["exchanges"]
    (entry,) = view["asked"]
    assert (entry["outcome"], entry["text"]) == ("denied", "Ciao") and len(entry["facts"]) >= 1
    assert [s["status"] for s in view["steps"]] == ["denied"]


@pytest.mark.parametrize("text", ["", "{", "[{}]", "3"])
def test_a_record_that_cannot_be_read(text):
    with pytest.raises(DatabaseError):
        read_exchanges(text)


def test_title():
    def title(request):
        return title_of([Exchange("non finita"), Exchange(request, run=RUN)])

    assert title("a\n b" + "x" * 300).startswith("a b") and len(title("x" * 300)) == 200
