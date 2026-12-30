from dataclasses import replace
from datetime import datetime, timezone

import pytest

from iris.exchange import Answer, Asked, Exchange, Failure, Fault, Limits, exchanges_as_text, read_exchanges, title_of
from iris.harness.database import DatabaseError
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult

AT = datetime(2026, 12, 23, 10, tzinfo=timezone.utc)
TURN = Turn(1, [ToolCall("c", "x", "{")], [ToolResult("c", "", "DENIED")], None, Usage(1, 2), "tool_calls")
RUN = AgentRun("r", [TURN], "Fine\ud800", StopReason.MAX_TURNS, Usage(1, 2), AT, AT, "3 turns")
ASKED = Asked(4, 1, 0, "Marta", "mail", "m@example.com", "Ciao", Answer.NO)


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


@pytest.mark.parametrize("text", ["", "{", "[{}]", "3"])
def test_a_record_that_cannot_be_read(text):
    with pytest.raises(DatabaseError):
        read_exchanges(text)


def test_title():
    def title(request):
        return title_of([Exchange("non finita"), Exchange(request, run=RUN)])

    assert title("a\n b" + "x" * 300).startswith("a b") and len(title("x" * 300)) == 200
