import json
import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from iris.config import ConfigError, load_settings
from iris.harness.gateway import ProviderError
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.tool_turn import DENIED, Outcome
from iris.harness.turn_controller import TurnController
from iris.live_conversation import (
    Answer,
    Asked,
    ConversationState,
    Exchange,
    Failure,
    Fault,
    Limits,
    LiveConversation,
)
from iris.schemas.context import ContextPolicy
from iris.schemas.effect import Shown
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.text import visible_only
from iris.schemas.tools import ToolResult
from iris.web import texts as words
from iris.modes import list_modes, open_mode
from iris.schemas.media import ExtractMode
from iris.web.view import page, read_steps, settings_of
from iris.workspace.workspace import Changed, Listing, WorkspaceFile
from tests.fakes import Answering
from tests.modes import a_mode, own_folders, write_mode, write_skill

NOTE = ("save_note", {"content": "Risotto", "tags": []})
MESSAGE = ("send_message", {"to": "Marta", "text": "Arrivo alle 8"})
UTC = "2026-12-20T17:00:00+00:00"


class Model(ScriptedProvider):
    def __init__(self, *steps, fault=None):
        super().__init__(steps or [answer("ok")])
        self.fault = fault

    def complete(self, messages, tools=None):
        if self.fault is not None and tools is not None:
            fault, self.fault = self.fault, None
            raise fault
        return super().complete(messages, tools)


def live(provider, *, policy=ContextPolicy(), controller=None) -> LiveConversation:
    """A Conversation whose every request is pursued before `ask` returns, every message denied."""
    spawn = Answering()
    spawn.live = LiveConversation(
        provider,
        a_mode("You are IRIS."),
        policy=policy,
        controller=controller or TurnController(),
        spawn=spawn,
    )
    return spawn.live


def message_asked(turn, position, name, channel, address, text, *, number=1, answer=Answer.NO):
    """A message put to the person, by default denied."""
    facts = (("name", name), ("channel", channel), ("address", address))
    return Asked(number, turn, position, Shown("send_message", facts, text), answer)


def shown(conversation, *requests):
    for text in requests:
        conversation.ask(conversation.state().id, text)
    return page(conversation.state())["exchanges"]


def one(provider, request="Ciao", **options):
    (exchange,) = shown(live(provider, **options), request)
    return exchange


def texts(exchange):
    return [s["text"] for s in exchange["steps"]]


def facts(entry) -> dict:
    return {f["label"]: f["value"] for f in entry["facts"]}


def call(name, arguments="{}", id="c1"):
    return ToolCall(id, name, arguments if isinstance(arguments, str) else json.dumps(arguments))


def by_hand(*steps, final="Fatto", reason=StopReason.COMPLETED, detail=None, asked=(), limits=None,
            message="Fatto", finish="stop", **fields):
    """An ended exchange whose only Turns are `steps` = (call, result) pairs, then a closing Turn."""
    turns = [Turn(1, [c for c, _ in steps], [r for _, r in steps], None)] if steps else []
    turns.append(Turn(len(turns) + 1, [], [], message, finish_reason=finish))
    run = AgentRun("r", turns, final, reason, Usage(0, 0), None, None, detail)
    exchange = Exchange("Richiesta", turns=tuple(turns), run=run, asked=tuple(asked), **fields)
    state = ConversationState("id", False, limits or Limits(8, 60, 1000), (exchange,))
    return page(state)["exchanges"][0]


def ok(call_, content="{}"):
    return call_, ToolResult(call_.id, content)


def bad(call_, error="boom"):
    return call_, ToolResult(call_.id, "", error)


# steps, one per row


def test_a_search_with_its_titles():
    exchange = one(Model(calls(("search_web", {"query": "risotto"})), answer("Ecco.")))
    (step,) = exchange["steps"]
    assert step["status"] == "done" and step["text"] == "Ha cercato «risotto»"
    assert step["detail"] == "Risotto alla milanese: the classic recipe"
    assert exchange["answer"] == "Ecco." and exchange["steps_title"] == "Ha cercato «risotto»"


def test_a_search_with_no_result():
    exchange = one(Model(calls(("search_web", {"query": "zzzzzz"})), answer("Niente.")))
    assert exchange["steps"][0]["detail"] == "Nessun risultato"


@pytest.mark.parametrize("arguments", ["not json", "[]", {"query": 5}, {}])
def test_a_search_without_a_readable_query_fails_without_it(arguments):
    exchange = one(Model(calls(("search_web", arguments)), answer("No.")))
    (step,) = exchange["steps"]
    assert step["status"] == "failed" and step["text"] == "Ricerca non riuscita" and step["detail"]


def test_search_arguments_not_json_in_a_hand_made_record():
    done = by_hand(ok(call("search_web", "not json"), '{"results": []}'))
    assert done["steps"][0]["text"] == "Ha cercato sul web"
    assert done["steps"][0]["detail"] == "Nessun risultato"
    failed = by_hand(bad(call("search_web", "[]")))
    assert failed["steps"][0]["text"] == "Ricerca non riuscita"


def test_a_failed_search_with_a_query():
    step = by_hand(bad(call("search_web", {"query": "x"}), "down"))["steps"][0]
    assert (step["status"], step["text"], step["detail"]) == ("failed", "Ricerca «x» non riuscita", "down")


def test_a_note_saved_and_not():
    exchange = one(Model(calls(NOTE, ("save_note", {"content": ""})), answer("Fatto.")))
    saved, refused = exchange["steps"]
    assert (saved["status"], saved["text"], saved["detail"]) == ("done", "Ha salvato una nota", "Risotto")
    assert (refused["status"], refused["text"]) == ("failed", "Nota non salvata") and refused["detail"]


def test_a_reminder_with_its_date_in_the_computer_time_zone(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        arguments = {"text": "Chiamare", "due_at": "2026-12-20T17:00:00+00:00"}
        exchange = one(Model(calls(("set_reminder", arguments)), answer("Fatto.")))
        step = exchange["steps"][0]
        assert step["text"] == "Ha creato un promemoria"
        assert step["detail"] == "Chiamare, domenica 20 dicembre 2026, 17:00"
        monkeypatch.setenv("TZ", "Etc/GMT-1")
        time.tzset()
        assert one(Model(calls(("set_reminder", arguments)), answer("Fatto.")))["steps"][0][
            "detail"
        ].endswith("18:00")
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.fixture
def time_zone(monkeypatch):
    """Set the time zone of the computer; `Etc/GMT-14` is 14 hours ahead of UTC."""

    def change(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield change
    monkeypatch.undo()
    time.tzset()


# The limits of the calendar, with time zones that push each past them.
LAST, FIRST = "9999-12-31T23:59:59Z", "0001-01-01T00:00:00+14:00"


@pytest.mark.parametrize(
    "zone, due_at, date",
    [
        ("Etc/GMT-1", LAST, "venerdì 31 dicembre 9999, 23:59"),
        ("UTC", LAST, "venerdì 31 dicembre 9999, 23:59"),
        ("UTC", FIRST, "lunedì 1 gennaio 1, 00:00"),
        ("Etc/GMT-14", FIRST, "lunedì 1 gennaio 1, 00:00"),
        ("Etc/GMT-1", "9999-12-31T22:59:59Z", "venerdì 31 dicembre 9999, 23:59"),
    ],
)
def test_a_reminder_at_the_limits_of_the_calendar_keeps_its_date(time_zone, zone, due_at, date):
    time_zone(zone)
    conversation = live(Model(calls(("set_reminder", {"text": "Fine", "due_at": due_at})), answer("Ok.")))
    (exchange,) = shown(conversation, "Ricordami")
    assert exchange["steps"][0]["detail"] == f"Fine, {date}"
    assert page(conversation.state())["records"]["reminders"][0]["text"] == date


@pytest.mark.parametrize("zone", ["Etc/GMT-14", "Etc/GMT+12"])
def test_extreme_outcomes_of_every_tool_never_break_the_page(time_zone, zone):
    time_zone(zone)
    long = "\U0001f35a\n" * 5000
    turns = [
        [("set_reminder", {"text": long, "due_at": due_at}) for due_at in (LAST, FIRST)],
        [("save_note", {"content": long, "tags": [long] * 50}), ("save_note", {"content": "\ud800"})],
        [("search_web", {"query": "a"}), ("search_web", {"query": long}), ("recall", {"query": "riso " + long})],
        [("read_archive", {"ref": "arc-1", "offset": 10**30, "limit": 10**30}), ("read_archive", {"ref": "arc-1"})],
        [("send_message", {"to": "Marta", "text": long})],
    ]
    provider = Model(*(calls(*turn) for turn in turns), answer(long))
    policy = ContextPolicy(max_tokens=10**8, max_tool_result_tokens=500)  # nothing is summarised
    conversation = live(provider, policy=policy)
    (exchange,) = shown(conversation, "Fai tutto")
    assert exchange["ended"] and len(exchange["steps"]) == sum(map(len, turns))
    done = {s.tool for s in read_steps(conversation.state().exchanges[0]) if s.status == "done"}
    assert done == {"set_reminder", "save_note", "search_web", "recall", "read_archive"}
    json.dumps(page(conversation.state()), ensure_ascii=False).encode()  # as the server sends it


def test_a_failed_then_a_good_reminder():
    good = {"text": "Chiamare", "due_at": "2026-12-20T17:00:00+00:00"}
    bad_date = {"text": "Chiamare", "due_at": "domani"}
    exchange = one(Model(calls(("set_reminder", bad_date)), calls(("set_reminder", good)), answer("Ok.")))
    assert exchange["steps_title"] == "2 passaggi, 1 non riuscito"
    assert texts(exchange) == ["Promemoria non creato", "Ha creato un promemoria"]
    assert exchange["steps"][0]["detail"]


def test_recall_and_the_archive():
    exchange = one(
        Model(calls(("recall", {"query": "x"}), ("read_archive", {"ref": "arc-9"})), answer("Ok."))
    )
    recall, archive = exchange["steps"]
    assert (recall["text"], recall["detail"]) == ("Ha cercato tra i ricordi", "Nessun ricordo")
    assert (archive["status"], archive["text"]) == ("failed", "Rilettura non riuscita")
    done = by_hand(ok(call("read_archive"), "text"), bad(call("recall", id="c2")))["steps"]
    assert done[0]["text"] == "Ha riletto una parte messa da parte"
    assert done[1]["text"] == "Ricerca tra i ricordi non riuscita"


def test_a_message_not_sent_names_its_recipient_and_goes_in_messages():
    exchange = one(Model(calls(NOTE, MESSAGE), answer("Non inviato.")), request="Scrivi a Marta")
    assert texts(exchange) == ["Ha salvato una nota", "Messaggio a Marta Rossi non inviato"]
    assert exchange["steps"][1]["status"] == "denied"
    (message,) = exchange["asked"]
    assert message["outcome"] == "denied"
    assert {**facts(message), "text": message["text"]} == {
        "A": "Marta Rossi", "Su": "telegram, @marta_rossi",  "text": "Arrivo alle 8",
    }
    assert exchange["steps_title"] == "2 passaggi, 1 non riuscito"


def test_a_message_sent_or_failed_in_a_hand_made_record():
    unsent = message_asked(1, 1, "Marta", "email", "m@x", "Ciao")
    steps = by_hand(
        ok(call("save_note")),
        ok(call("send_message", id="c2"), "{}"),
        asked=[unsent],
    )["steps"]
    assert steps[1]["text"] == "Ha inviato un messaggio a Marta"
    failed = by_hand(bad(call("send_message")))["steps"][0]
    assert failed["text"] == "Messaggio non inviato"
    denied = by_hand(bad(call("send_message"), DENIED))["steps"][0]
    assert denied["status"] == "denied" and denied["text"] == "Messaggio non inviato"


def test_the_name_in_a_denied_message_is_matched_by_turn_and_position():
    turns = [
        Turn(1, [call("save_note"), call("send_message", id="a")], [ToolResult("c1", "{}"), ToolResult("a", "", DENIED)], None),
        Turn(2, [call("send_message", id="b")], [ToolResult("b", "", DENIED)], None),
    ]
    asked = (message_asked(1, 1, "Uno", "email", "u", "t"), message_asked(2, 0, "Due", "email", "d", "t", number=2))
    exchange = Exchange("r", turns=tuple(turns), asked=asked)
    shown_ = page(ConversationState("i", True, Limits(8, None, None), (exchange,)))["exchanges"][0]
    assert texts(shown_)[1:] == ["Messaggio a Uno non inviato", "Messaggio a Due non inviato"]


def test_a_tool_the_page_does_not_know():
    exchange = one(Model(calls(("paint", {"colour": "red"})), answer("No.")))
    assert exchange["steps"][0]["text"] == "paint: non riuscito"
    steps = by_hand(ok(call("paint")), bad(call("paint", id="2"), DENIED))["steps"]
    assert [s["text"] for s in steps] == ["paint: fatto", "paint: negato"]
    assert [s["status"] for s in steps] == ["done", "denied"]


def test_two_calls_with_the_same_id_keep_their_own_outcomes():
    a, b = call("save_note", {"content": "uno"}, "same"), call("save_note", {"content": "due"}, "same")
    exchange = by_hand(ok(a, '{"content": "uno"}'), bad(b, "no"))
    assert [(s["status"], s["text"]) for s in exchange["steps"]] == [
        ("done", "Ha salvato una nota"), ("failed", "Nota non salvata"),
    ]
    assert exchange["steps"][0]["detail"] == "uno" and exchange["steps"][1]["detail"] == "no"


def test_read_steps_gives_the_tool_with_each_step():
    record = Exchange("r", turns=(Turn(1, [call("recall"), call("x", id="2")], [ToolResult("c1", "[]")], None),))
    (step,) = read_steps(record)
    assert (step.tool, step.status, step.text, step.detail) == (
        "recall", "done", "Ha cercato tra i ricordi", "Nessun ricordo",
    )


def test_calls_without_an_outcome_are_not_steps():
    exchange = by_hand(ok(call("save_note"), '{"content": "a"}'))
    assert len(exchange["steps"]) == 1 and exchange["steps_title"] == "Ha salvato una nota"
    assert by_hand()["steps_title"] is None and by_hand()["steps"] == []


# stops and answers


def test_the_turn_limit():
    exchange = one(Model(calls(NOTE), answer("x")), controller=TurnController(max_turns=1))
    assert exchange["stopped"] == "Fermata prima di finire"
    assert exchange["answer"] == "Mi sono fermata prima di finire: ho raggiunto il limite di 1 turno."
    assert exchange["details"] is None and exchange["steps_title"] == "Ha salvato una nota"
    exchange = one(Model(calls(NOTE), answer("x")), controller=TurnController(max_turns=8))
    assert exchange["stopped"] is None


@pytest.mark.parametrize(
    "reason, limits, sentence",
    [
        (StopReason.MAX_TURNS, Limits(8, 60, 100), "8 turni"),
        (StopReason.MAX_TIME, Limits(8, 1, 100), "1 secondo"),
        (StopReason.MAX_TIME, Limits(8, 60, 100), "60 secondi"),
        (StopReason.MAX_COST, Limits(8, 60, 1), "1 token"),
        (StopReason.MAX_COST, Limits(8, 60, 900), "900 token"),
    ],
)
def test_the_limits_come_from_the_state(reason, limits, sentence):
    exchange = by_hand(final="program", reason=reason, limits=limits, message=None)
    assert exchange["answer"] == f"Mi sono fermata prima di finire: ho raggiunto il limite di {sentence}."
    assert exchange["stopped"] == "Fermata prima di finire"


def test_a_limit_that_is_not_in_the_state():
    exchange = by_hand(final="p", reason=StopReason.MAX_TIME, limits=Limits(8, None, None), message=None)
    assert exchange["answer"] == "Mi sono fermata prima di finire."


def test_the_model_cannot_be_reached():
    exchange = one(Model(ProviderError("rete\ngiù")))
    assert exchange["stopped"] == "Fermata prima di finire"
    assert exchange["answer"] == "Non riesco a raggiungere il modello."
    assert exchange["details"] == "rete giù" and exchange["ended"]


def test_the_context_does_not_fit():
    exchange = one(Model(), request="x" * 200_000, policy=ContextPolicy(max_tokens=20_000))
    assert exchange["stopped"] == "Fermata prima di finire"
    assert exchange["answer"] == (
        "Non ci sta più nulla: scrivi un messaggio più breve o apri una nuova conversazione."
    )
    assert exchange["details"].startswith("context budget of")


def test_an_incomplete_answer_shows_its_text():
    cut = LLMResponse("Il risotto si fa", [], Usage(1, 1), "length")
    exchange = one(Model(cut))
    assert exchange["stopped"] == "Risposta incompleta"
    assert exchange["answer"] == "Il risotto si fa"
    assert "length" in exchange["details"]


def test_an_incomplete_answer_with_no_text():
    cut = LLMResponse("", [], Usage(1, 1), "length")
    exchange = one(Model(cut))
    assert exchange["stopped"] == "Risposta incompleta"
    assert exchange["answer"] == "Il modello si è interrotto prima di rispondere."


def test_an_incomplete_answer_with_no_text_points_to_the_steps():
    cut = LLMResponse("", [], Usage(1, 1), "length")
    exchange = one(Model(calls(NOTE), cut))
    assert exchange["stopped"] == "Risposta incompleta"
    assert exchange["answer"] == (
        "Il modello si è interrotto prima di rispondere: qui sotto trovi cosa ho fatto."
    )
    assert texts(exchange) == ["Ha salvato una nota"]


def test_no_text_from_the_model_points_to_the_steps():
    exchange = one(Model(calls(NOTE), answer("")))
    assert exchange["stopped"] is None
    assert exchange["answer"] == "Non ho scritto una risposta: qui sotto trovi cosa ho fatto."
    assert one(Model(answer(" \n")))["answer"] == "Non ho scritto una risposta."


AFTER_DENIAL = "Dopo il messaggio non inviato non sono riuscita a scrivere una risposta: qui sotto trovi cosa ho fatto."


@pytest.mark.parametrize(
    "steps, options",
    [
        ([calls(MESSAGE), ProviderError("down")], {}),
        ([calls(MESSAGE), answer("x")], {"controller": TurnController(max_tokens=15)}),
        ([calls(NOTE), calls(NOTE, MESSAGE), ProviderError("down")], {}),
        (
            [calls(("send_message", {"to": "Marta", "text": "ciao " * 3000})), answer("x")],
            {"policy": ContextPolicy(max_tokens=2000, max_tool_result_tokens=500)},
        ),
    ],
    ids=["model down", "token limit", "model down after a note", "budget"],
)
def test_no_answer_after_a_denial(steps, options):
    conversation = live(Model(*steps), **options)
    (exchange,) = shown(conversation, "Scrivi a Marta")
    assert conversation.state().exchanges[0].run.stop_reason is StopReason.DENIED
    assert (exchange["stopped"], exchange["answer"]) == ("Fermata prima di finire", AFTER_DENIAL)
    assert exchange["details"] is None and len(exchange["asked"]) == 1


@pytest.mark.parametrize("reason", ["length", "content_filter", "other"])
@pytest.mark.parametrize(
    "text, answer_",
    [
        ("Non ho inviato il", "Non ho inviato il"),
        ("", "Il modello si è interrotto prima di rispondere: qui sotto trovi cosa ho fatto."),
        (" \n", "Il modello si è interrotto prima di rispondere: qui sotto trovi cosa ho fatto."),
    ],
)
def test_an_answer_cut_short_after_a_denial(reason, text, answer_):
    exchange = one(Model(calls(MESSAGE), LLMResponse(text, [], Usage(1, 1), reason)))
    assert (exchange["stopped"], exchange["answer"]) == ("Risposta incompleta", answer_)


def test_a_complete_answer_after_a_denial():
    exchange = one(Model(calls(MESSAGE), answer("Non l'ho inviato.")))
    assert (exchange["stopped"], exchange["answer"]) == (None, "Non l'ho inviato.")
    blank = one(Model(calls(MESSAGE), answer(" ")))
    assert (blank["stopped"], blank["answer"]) == (
        None, "Non ho scritto una risposta: qui sotto trovi cosa ho fatto.",
    )


@pytest.mark.parametrize(
    "fault, answer_",
    [
        (ConfigError("no\nsign-in"), "Non ho accesso al modello. Non ricorderò questa richiesta."),
        (RuntimeError("x"), "Qualcosa è andato storto. Non ricorderò questa richiesta."),
    ],
)
def test_a_fault_outside_the_record(fault, answer_):
    conversation = live(Model(fault=fault))
    (exchange,) = shown(conversation, "Ciao")
    assert exchange["stopped"] == "Fermata prima di finire" and exchange["answer"] == answer_
    assert exchange["details"] and exchange["ended"] and exchange["steps"] == []


@pytest.mark.parametrize("fault", [ConfigError("no sign-in"), RuntimeError("x")])
def test_a_marked_request_that_fails_is_not_said_to_be_kept(fault):
    conversation = live(Model(fault=fault))
    conversation.ask(conversation.state().id, "Siamo in 6", protected=True)
    (exchange,) = page(conversation.state())["exchanges"]
    assert exchange["answer"].endswith("Non ricorderò questa richiesta.")
    assert exchange["kept"] is False


def test_a_marked_request_is_said_to_be_kept_while_it_is_pursued():
    exchange = Exchange("Siamo in 6", protected=True)
    state = ConversationState("i", True, Limits(8, None, None), (exchange,))
    assert page(state)["exchanges"][0]["kept"] is True


def test_a_fault_keeps_the_steps_already_done():
    turn = Turn(1, [call("save_note")], [ToolResult("c1", '{"content": "a"}')], None)
    exchange = Exchange("r", turns=(turn,), failure=Failure(Fault.UNEXPECTED, "KeyError"))
    shown_ = page(ConversationState("i", False, Limits(8, None, None), (exchange,)))["exchanges"][0]
    assert texts(shown_) == ["Ha salvato una nota"] and shown_["details"] == "KeyError"


# notices, text, shape


def test_notices():
    exchange = by_hand(compacted=True)
    assert exchange["notice"] == "I messaggi più vecchi sono stati riassunti. IRIS può ancora rileggerli."
    exchange = by_hand(compacted=True, restarted=True)
    assert exchange["notice"] == (
        "Ho ricominciato con l'essenziale: il resto posso ancora rileggerlo."
    )
    assert by_hand()["notice"] is None


def test_kept_in_mind():
    assert by_hand(protected=True)["kept"] is True and by_hand()["kept"] is False


def test_invisible_characters_become_spaces_and_markup_stays():
    markup = "<img src=x onerror=alert(1)>"
    exchange = one(Model(answer(f"{markup} x\u202ey")), request="r\u202es")
    assert exchange["answer"] == f"{markup} x y" and exchange["request"] == "r s"
    note = by_hand(ok(call("save_note"), '{"content": "a\\u202eb"}'))
    assert note["steps"][0]["detail"] == "a b"


def test_a_run_in_progress():
    turn = Turn(1, [call("save_note"), call("recall", id="2")], [ToolResult("c1", '{"content": "a"}')], None)
    exchange = Exchange("r", turns=(turn,))
    state = ConversationState("i", True, Limits(8, None, None), (exchange,))
    view = page(state)
    shown_ = view["exchanges"][0]
    assert view["working"] is True and view["id"] == "i"
    assert shown_["ended"] is False and shown_["answer"] is None and shown_["stopped"] is None
    assert len(shown_["steps"]) == 1


def test_the_page_is_json():
    conversation = live(Model(calls(NOTE, MESSAGE), answer("Ok.")))
    shown(conversation, "Uno", "Due")
    view = page(conversation.state())
    assert json.loads(json.dumps(view)) == view
    assert set(view) == {"id", "working", "exchanges", "pending", "waiting", "records", "outbox", "memory", "unsaved", "kept", "saved", "runs", "knowledge", "files"}
    assert set(view["exchanges"][0]) == {
        "request", "kept", "notice", "steps", "steps_title", "asked", "stopped", "answer",
        "details", "ended", "sources", "pages", "attachments", "documents", "mode_changed", "plan",
    }
    assert set(view["exchanges"][0]["steps"][0]) >= {"status", "text", "detail"}


def test_odd_outcomes_never_raise():
    weird = by_hand(
        ok(call("save_note", "[]"), "not json"),
        ok(call("set_reminder", "null", "2"), '{"text": 5, "due_at": "nope"}'),
        ok(call("set_reminder", "{}", "3"), '{"text": "a", "due_at": 7}'),
        ok(call("search_web", "{}", "4"), '{"results": [1, {"title": 2}, {"title": "T"}]}'),
        ok(call("recall", "{}", "5"), "{}"),
    )
    assert len(weird["steps"]) == 5
    assert weird["steps"][3]["detail"] == "T"
    json.dumps(weird)


# the steps' title, more

def test_two_steps_done_and_two_failed():
    both = by_hand(ok(call("save_note"), '{"content": "a"}'), ok(call("recall", id="2"), "[]"))
    assert both["steps_title"] == "2 passaggi"
    failed = by_hand(bad(call("save_note")), bad(call("set_reminder", id="2")))
    assert failed["steps_title"] == "2 passaggi, 2 non riusciti"


def test_a_failed_note_and_reminder_carry_the_error_as_detail():
    steps = by_hand(bad(call("save_note"), "no note"), bad(call("set_reminder", id="2"), "no date"))["steps"]
    assert [s["detail"] for s in steps] == ["no note", "no date"]


# the views: what waits, the Records and the Outbox


@pytest.mark.parametrize("answer", [Answer.WAITING, Answer.YES])
def test_a_message_not_denied_is_not_shown_as_denied(answer):
    asked = message_asked(1, 0, "Marta Rossi", "telegram", "@marta_rossi", "Ciao", answer=answer)
    (message,) = by_hand(ok(call("send_message")), asked=[asked])["asked"]
    assert message["outcome"] != "denied"


def view_of(*exchanges, working=False):
    return page(ConversationState("id", working, Limits(8, None, None), tuple(exchanges)))


def records_of(*exchanges, working=False):
    return view_of(*exchanges, working=working)["records"]


def outbox_of(*exchanges):
    return view_of(*exchanges)["outbox"]


def ended(*steps, asked=()):
    turns = [Turn(1, [c for c, _ in steps], [r for _, r in steps], None), Turn(2, [], [], "Ok")]
    run = AgentRun("r", turns, "Ok", StopReason.COMPLETED, Usage(0, 0), None, None, None)
    return Exchange("Richiesta", turns=tuple(turns), run=run, asked=tuple(asked))


def test_a_search_a_note_and_a_reminder(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        reminder = {"text": "Chiamare", "due_at": UTC}
        conversation = live(
            Model(calls(("search_web", {"query": "risotto"}), ("save_note", {"content": "Spesa\nlatte\npane"}),
                        ("set_reminder", reminder)), answer("Fatto."))
        )
        shown(conversation, "Fai")
        view = page(conversation.state())
    finally:
        monkeypatch.undo()
        time.tzset()
    assert view["records"]["notes"] == [{"title": "Spesa", "text": "latte\npane", "exchange": 0}]
    assert view["records"]["reminders"] == [
        {"title": "Chiamare", "text": "domenica 20 dicembre 2026, 17:00", "exchange": 0}
    ]
    assert view["records"]["missed"] == [] and view["outbox"] == {"sent": [], "missed": [], "earlier": []}


def test_a_note_of_one_line_has_no_text():
    records = records_of(ended(ok(call("save_note"), '{"content": "Risotto"}')))
    assert records["notes"] == [{"title": "Risotto", "text": None, "exchange": 0}]


def test_a_new_conversation_lists_nothing_though_the_seed_has_notes():
    conversation = live(Model())
    view = page(conversation.state())
    assert view["records"] == {"reminders": [], "notes": [], "missed": [], "earlier": []}
    assert view["outbox"] == {"sent": [], "missed": [], "earlier": []} and view["waiting"] == []


def test_a_failed_reminder_then_set_is_not_missed_alone_it_is():
    good = {"text": "Chiamare", "due_at": UTC}
    both = records_of(ended(bad(call("set_reminder", id="a"), "no"), ok(call("set_reminder", good, "b"), json.dumps(good))))
    assert both["missed"] == [] and len(both["reminders"]) == 1
    alone = records_of(ended(bad(call("set_reminder"), "no date")))
    assert alone["missed"] == [{"title": "Promemoria non creato", "text": "no date", "exchange": 0}]


def test_done_then_failed_is_missed():
    records = records_of(ended(ok(call("save_note", id="a"), '{"content": "x"}'), bad(call("save_note", id="b"), "no")))
    assert [m["title"] for m in records["missed"]] == ["Nota non salvata"]
    assert len(records["notes"]) == 1


def test_a_failed_search_is_told_by_its_step_alone():
    view = view_of(ended(bad(call("search_web", {"query": "risotto"}), "no"), bad(call("recall", id="r"), "no")))
    assert len(view["exchanges"][0]["steps"]) == 2
    assert view["records"]["missed"] == [] and view["outbox"]["missed"] == []


def test_what_failed_is_listed_with_its_kind():
    view = view_of(ended(bad(call("save_note"), "no"), bad(call("send_message", id="m"), "no")))
    assert [m["title"] for m in view["records"]["missed"]] == ["Nota non salvata"]
    assert [m["title"] for m in view["outbox"]["missed"]] == ["Messaggio non inviato"]


def test_a_later_done_in_another_request_does_not_put_a_failure_right():
    first = ended(bad(call("save_note"), "no"))
    second = ended(ok(call("save_note"), '{"content": "x"}'))
    assert len(records_of(first, second)["missed"]) == 1


def test_a_denied_message_is_missed_with_its_text():
    unsent = message_asked(1, 0, "Marta Rossi", "telegram", "@marta_rossi", "Arrivo alle 8")
    outbox = outbox_of(ended(bad(call("send_message"), DENIED), asked=[unsent]))
    assert outbox["missed"] == [{"title": "Messaggio a Marta Rossi", "text": "Arrivo alle 8", "exchange": 0}]
    assert outbox["sent"] == []


def test_a_message_sent_is_listed():
    sent = call("send_message", {"to": "Marta", "text": "Ciao"})
    outbox = outbox_of(ended(ok(sent)))
    assert outbox["sent"] == [{"title": "Marta", "text": "Ciao", "exchange": 0}]


def test_a_message_approved_and_failed_is_missed_though_a_later_one_is_sent():
    marta = call("send_message", {"to": "marta", "text": "Arrivo alle 8"}, "c1")
    luca = call("send_message", {"to": "luca", "text": "Ciao"}, "c2")
    asked = [
        message_asked(1, 0, "Marta Rossi", "telegram", "@marta_rossi", "Arrivo alle 8", number=1, answer=Answer.YES),
        message_asked(1, 1, "Luca Bianchi", "email", "luca@example.com", "Ciao", number=2, answer=Answer.YES),
    ]
    outbox = outbox_of(ended(bad(marta), ok(luca), asked=asked))
    assert [m["title"] for m in outbox["sent"]] == ["Luca Bianchi"]
    assert [(m["title"], m["text"]) for m in outbox["missed"]] == [("Messaggio a Marta Rossi", "boom")]


def test_a_message_never_put_to_the_person_and_then_sent_is_not_missed():
    unknown = call("send_message", {"to": "Mrta", "text": "Arrivo alle 8"}, "c1")
    marta = call("send_message", {"to": "Marta", "text": "Arrivo alle 8"}, "c2")
    asked = [message_asked(1, 1, "Marta Rossi", "telegram", "@marta_rossi", "Arrivo alle 8", answer=Answer.YES)]
    outbox = outbox_of(ended(bad(unknown), ok(marta), asked=asked))
    assert outbox["missed"] == [] and len(outbox["sent"]) == 1


def test_three_exchanges_keep_their_position():
    notes = [ended(ok(call("save_note"), json.dumps({"content": f"n{i}"}))) for i in range(3)]
    empty = Exchange("r")
    records = records_of(notes[0], empty, notes[1], notes[2])
    assert [(n["title"], n["exchange"]) for n in records["notes"]] == [("n0", 0), ("n1", 2), ("n2", 3)]


def test_a_run_in_progress_is_in_the_records():
    turn = Turn(1, [call("save_note"), call("set_reminder", id="2")],
                [ToolResult("c1", '{"content": "a"}'), ToolResult("2", "", "no")], None)
    records = records_of(Exchange("r", turns=(turn,)), working=True)
    assert len(records["notes"]) == 1 and len(records["missed"]) == 1


def test_the_records_are_json_and_clean():
    records = records_of(ended(ok(call("save_note"), '{"content": "a\\u200bb"}')))
    assert json.loads(json.dumps(records)) == records
    assert records["notes"][0]["title"] == "a b"


# the Pending call and the outcome of a message

def with_asked(*steps, answer=Answer.WAITING, name="Marta Rossi"):
    asked = message_asked(1, 0, name, "telegram", "@marta_rossi", "Arrivo alle 8", answer=answer)
    turns = (Turn(1, [c for c, _ in steps], [r for _, r in steps], None),) if steps else ()
    exchange = Exchange("Scrivi a Marta", turns=turns, asked=(asked,))
    return page(ConversationState("id", True, Limits(8, None, None), (exchange,)))


def test_a_waiting_call_is_pending_and_among_what_waits():
    view = with_asked()
    assert view["pending"] == {
        "number": 1,
        "yes": "Invia a Marta",
        "no": "Non inviare",
        "said": "Messaggio a Marta Rossi: aspetta la tua decisione",
        "leaving": "Il messaggio a Marta Rossi in attesa non verrà inviato.",
        "hold": "Prima decidi sul messaggio in attesa",
        "heading": "Apri il messaggio per decidere",
    }
    (message,) = view["exchanges"][0]["asked"]
    assert message["outcome"] == "waiting" and message["question"] == "Invio questo messaggio?"
    assert message["title"] is None and message["file"] is None and message["lost"] is None
    assert facts(message) == {"A": "Marta Rossi", "Su": "telegram, @marta_rossi"}
    assert (message["text"], message["text_label"]) == ("Arrivo alle 8", None)
    assert view["waiting"] == [{"title": "Messaggio a Marta Rossi", "text": "Arrivo alle 8", "exchange": 0}]
    assert view["outbox"] == {"sent": [], "missed": [], "earlier": []}
    assert view["exchanges"][0]["steps"] == []


def test_nothing_is_pending_once_decided():
    view = with_asked(bad(call("send_message"), DENIED), answer=Answer.NO)
    assert view["pending"] is None and view["waiting"] == []


def test_a_message_sent_carries_the_contacts_name_not_the_calls():
    sent = call("send_message", {"to": "marta", "text": "Arrivo alle 8"})
    view = with_asked(ok(sent), answer=Answer.YES)
    (message,) = view["exchanges"][0]["asked"]
    assert (message["outcome"], message["title"], message["why"]) == ("done", "Messaggio inviato", None)
    assert facts(message)["A"] == "Marta Rossi" and message["details"] is None and message["question"] is None
    assert view["exchanges"][0]["steps"][0]["text"] == "Ha inviato un messaggio a Marta Rossi"
    assert view["outbox"]["sent"] == [{"title": "Marta Rossi", "text": "Arrivo alle 8", "exchange": 0}]
    assert view["outbox"]["missed"] == []


def test_a_message_approved_and_not_yet_sent_asks_nothing():
    view = with_asked(answer=Answer.YES)
    (message,) = view["exchanges"][0]["asked"]
    assert (message["outcome"], message["title"], message["why"]) == ("working", "Invio in corso", None)
    assert view["pending"] is None and view["waiting"] == []


def test_a_message_denied_by_choice():
    view = with_asked(bad(call("send_message"), DENIED), answer=Answer.NO)
    (message,) = view["exchanges"][0]["asked"]
    assert (message["outcome"], message["title"], message["why"]) == (
        "denied", "Messaggio non inviato", "Hai scelto di non inviarlo.",
    )
    assert view["outbox"]["missed"] == [{"title": "Messaggio a Marta Rossi", "text": "Arrivo alle 8", "exchange": 0}]


def test_a_message_approved_and_then_failed():
    view = with_asked(bad(call("send_message"), "telegram down"), answer=Answer.YES)
    (message,) = view["exchanges"][0]["asked"]
    assert (message["outcome"], message["title"], message["why"], message["details"]) == (
        "failed", "Messaggio non inviato", "L'invio non è riuscito.", "telegram down",
    )
    assert view["outbox"]["missed"] == [{"title": "Messaggio a Marta Rossi", "text": "telegram down", "exchange": 0}]
    assert view["outbox"]["sent"] == []


def test_the_steps_of_the_turn_in_progress_follow_those_of_the_turns():
    done = Turn(1, [call("save_note")], [ToolResult("c1", '{"content": "x"}')], None)
    now = (Outcome(call("recall", id="r"), ToolResult("r", "[]")),)
    exchange = Exchange("r", turns=(done,), current=now)
    view = page(ConversationState("id", True, Limits(8, None, None), (exchange,)))
    assert texts(view["exchanges"][0]) == ["Ha salvato una nota", "Ha cercato tra i ricordi"]
    ended_ = Exchange("r", turns=(done,), current=now, failure=Failure(Fault.UNEXPECTED, "x"))
    view = page(ConversationState("id", False, Limits(8, None, None), (ended_,)))
    assert texts(view["exchanges"][0]) == ["Ha salvato una nota", "Ha cercato tra i ricordi"]


def test_a_message_in_the_turn_in_progress_is_matched_by_its_future_turn_index():
    done = Turn(1, [call("save_note")], [ToolResult("c1", "{}")], None)
    now = (Outcome(call("send_message", id="s"), ToolResult("s", "")),)
    asked = message_asked(2, 0, "Marta Rossi", "telegram", "@m", "Ciao", answer=Answer.YES)
    exchange = Exchange("r", turns=(done,), current=now, asked=(asked,))
    view = page(ConversationState("id", True, Limits(8, None, None), (exchange,)))
    assert view["exchanges"][0]["asked"][0]["outcome"] == "done"
    assert texts(view["exchanges"][0])[1] == "Ha inviato un messaggio a Marta Rossi"


def test_markup_in_a_name_is_shown_as_text():
    view = with_asked(name="<b>Marta</b> Rossi")
    assert view["pending"]["said"] == "Messaggio a <b>Marta</b> Rossi: aspetta la tua decisione"
    assert view["pending"]["yes"] == "Invia a <b>Marta</b>"
    assert facts(view["exchanges"][0]["asked"][0])["A"] == "<b>Marta</b> Rossi"
    assert view["waiting"][0]["title"] == "Messaggio a <b>Marta</b> Rossi"
    assert json.loads(json.dumps(view)) == view


# the question, the outcome and the wait of a file

NOW_OF_FILES = datetime(2026, 12, 31, 12, 0).astimezone()
APPUNTI = (("path", "appunti.md"), ("size", "1200"), ("modified", "2026-12-30T18:02:00"))
CHANGED = str(Changed())


def about_a_file(action="replace_file", text="pagare la bolletta", *, answer=Answer.WAITING, result=None,
                 facts_=APPUNTI, tool="write_file", there=True):
    """The page of one request whose one call was put to the person."""
    asked = Asked(1, 1, 0, Shown(action, facts_, text), answer)
    turns = () if result is None else (Turn(1, [call(tool)], [result], None),)
    exchange = Exchange("Riscrivi appunti.md", turns=turns, asked=(asked,))
    state = ConversationState("id", True, Limits(8, None, None), (exchange,))
    return page(state, now=NOW_OF_FILES, there=lambda path: there)


def the_question(view) -> dict:
    (entry,) = view["exchanges"][0]["asked"]
    return entry


def test_a_replacement_asked():
    view = about_a_file()
    assert the_question(view) == {
        "number": 1,
        "outcome": "waiting",
        "question": "Sostituisco questo file?",
        "title": None,
        "why": None,
        "facts": [
            {"label": "File", "value": "appunti.md"},
            {"label": "Adesso", "value": "1,2 kB, del 30 dicembre 18:02"},
        ],
        "file": {"path": "appunti.md", "name": "appunti.md", "there": True},
        "lost": "Il contenuto di adesso andrà perso.",
        "text": "pagare la bolletta",
        "text_label": "Al suo posto:",
        "details": None,
    }
    assert view["pending"] == {
        "number": 1,
        "yes": "Sostituisci appunti.md",
        "no": "Lascia com'è",
        "said": "Sostituire appunti.md: aspetta la tua decisione",
        "leaving": "Il file appunti.md resterà com'è.",
        "hold": "Prima decidi sul file in attesa",
        "heading": "Apri la domanda per decidere",
    }
    assert view["waiting"] == [{"title": "Sostituire appunti.md", "text": "pagare la bolletta", "exchange": 0}]


def test_a_deletion_asked_has_no_new_text():
    view = about_a_file("delete_file", None, tool="delete_file")
    question = the_question(view)
    assert question["question"] == "Cancello questo file?" and question["lost"] == "Non si può recuperare."
    assert (question["text"], question["text_label"]) == (None, None)
    assert (view["pending"]["yes"], view["pending"]["no"]) == ("Cancella appunti.md", "Lascia com'è")
    assert view["pending"]["said"] == "Cancellare appunti.md: aspetta la tua decisione"
    assert view["waiting"] == [{"title": "Cancellare appunti.md", "text": None, "exchange": 0}]


def test_a_file_gone_while_its_question_waits_has_no_download():
    assert the_question(about_a_file(there=False))["file"] == {"path": "appunti.md", "name": "appunti.md", "there": False}


def test_an_empty_new_text_is_told():
    question = the_question(about_a_file(text=""))
    assert (question["text"], question["text_label"]) == (None, "Il file resterà vuoto.")
    assert about_a_file(text="")["waiting"][0]["text"] == "Il file resterà vuoto."
    replaced = the_question(about_a_file(text="", answer=Answer.YES, result=ToolResult("c1", "{}", approved=True)))
    assert replaced["text_label"] == "Ora il file è vuoto."
    left = the_question(about_a_file(text="", answer=Answer.NO))
    assert left["text_label"] == "Il nuovo testo era vuoto."


def test_a_document_says_its_new_format():
    document = (("path", "riepilogo.pdf"), ("size", "24000"), ("format", "pdf"))
    question = the_question(about_a_file(text="# Riepilogo", facts_=document, tool="crea_documento"))
    assert facts(question) == {"File": "riepilogo.pdf", "Adesso": "24 kB", "Formato": "PDF"}


@pytest.mark.parametrize(
    ("size", "modified", "said"),
    [
        ("1", "2026-12-30T18:02:00", "1 byte, del 30 dicembre 18:02"),
        ("999", "2026-12-08T09:05:00", "999 byte, dell'8 dicembre 09:05"),
        ("2000", "2026-11-11T09:05:00", "2 kB, dell'11 novembre 09:05"),
        ("1500000", "2025-12-30T18:02:00", "1,5 MB, del 30 dicembre 2025 18:02"),
        ("molti", "ieri", "molti, ieri"),
        ("9" * 5000, "ieri", "9" * 5000 + ", ieri"),  # longer than Python turns into a number
    ],
)
def test_the_size_and_date_of_the_file_asked_about(size, modified, said):
    given = (("path", "a.md"), ("size", size), ("modified", modified))
    assert facts(the_question(about_a_file(facts_=given)))["Adesso"] == said


@pytest.mark.parametrize(
    ("action", "tool", "title", "working"),
    [
        ("replace_file", "write_file", "File sostituito", "Sostituzione in corso"),
        ("delete_file", "delete_file", "File cancellato", "Cancellazione in corso"),
    ],
)
def test_the_outcome_of_a_yes_for_a_file(action, tool, title, working):
    running = about_a_file(action, answer=Answer.YES, tool=tool)
    assert (the_question(running)["outcome"], the_question(running)["title"]) == ("working", working)
    assert running["pending"] is None and running["waiting"] == []
    done = the_question(about_a_file(action, answer=Answer.YES, tool=tool, result=ToolResult("c1", "{}", approved=True)))
    assert (done["outcome"], done["title"], done["why"], done["details"]) == ("done", title, None, None)
    assert facts(done) == {"File": "appunti.md"}  # the path, and the new text
    assert (done["question"], done["lost"], done["file"]) == (None, None, None)
    assert done["text"] == "pagare la bolletta"


def test_a_file_left_by_choice():
    left = the_question(about_a_file(answer=Answer.NO, result=ToolResult("c1", "", DENIED)))
    assert (left["outcome"], left["title"], left["why"]) == (
        "denied", "File non toccato", "Hai scelto di lasciarlo com'era.",
    )
    assert (left["text"], left["text_label"], left["details"]) == ("pagare la bolletta", "Nuovo testo:", None)


def test_a_file_changed_after_it_was_shown_is_told_apart_from_other_failures():
    changed = the_question(about_a_file(answer=Answer.YES, result=ToolResult("c1", "", CHANGED)))
    assert (changed["outcome"], changed["title"], changed["why"], changed["details"]) == (
        "failed", "File non toccato", "È cambiato dopo che te l'ho mostrato.", None,
    )
    other = the_question(about_a_file(answer=Answer.YES, result=ToolResult("c1", "", "Permission denied")))
    assert (other["title"], other["why"], other["details"]) == ("File non toccato", None, "Permission denied")


def test_the_outbox_holds_no_file():
    for answer_, result in [
        (Answer.YES, ToolResult("c1", "{}", approved=True)),
        (Answer.NO, ToolResult("c1", "", DENIED)),
        (Answer.YES, ToolResult("c1", "", CHANGED)),
    ]:
        assert about_a_file(answer=answer_, result=result)["outbox"] == {"sent": [], "missed": [], "earlier": []}


def test_an_action_without_words_is_told_by_its_name():
    given = (("service", "calendario"), ("size", "12"))
    view = about_a_file("add_event", "Riunione", facts_=given, tool="add_event")
    question = the_question(view)
    assert question["question"] == "add_event" and question["file"] is None and question["lost"] is None
    assert facts(question) == {"service": "calendario", "size": "12"}  # a fact without a label: its key
    assert (question["text"], question["text_label"]) == ("Riunione", None)
    assert (view["pending"]["yes"], view["pending"]["no"]) == ("Approva", "Non approvare")
    assert view["pending"]["said"] == "add_event: aspetta la tua decisione"
    assert view["waiting"] == [{"title": "add_event", "text": "Riunione", "exchange": 0}]
    denied = the_question(about_a_file("add_event", answer=Answer.NO, facts_=given))
    assert denied["title"] == "add_event: non approvato"


@pytest.mark.parametrize("action", ["send_message", "replace_file", "delete_file", "add_event"])
@pytest.mark.parametrize("answer_", list(Answer))
def test_an_altered_question_never_breaks_the_page_and_can_be_answered(action, answer_):
    view = about_a_file(action, None, facts_=(), answer=answer_)
    assert json.loads(json.dumps(view)) == view
    assert the_question(view)["facts"] == []
    if answer_ is Answer.WAITING:
        pending = view["pending"]
        assert pending["yes"] and pending["no"] and pending["said"] and pending["leaving"]
        assert len(view["waiting"]) == 1


# each read as itself: as it is where every character is seen, else quoted as on the terminal
NAMES = {
    "a b.md": "a b.md",
    "a  b.md": "a  b.md",
    "a\nb.md": '"a\\nb.md"',
    "a\xa0b.md": '"a\\u00a0b.md"',
    " a b.md": '" a b.md"',
    "a b.md ": '"a b.md "',
    '" a b.md"': '"\\" a b.md\\""',  # a name that reads as one of the quoted ones
    '"a\\nb.md"': '"\\"a\\\\nb.md\\""',
    " \\n": '" \\\\n"',  # a backslash between the quotes of a name with a space: not a line break
    " \n": '" \\n"',
    "caffè.md": "caffè.md",
    "caffe\u0300.md": '"caffe\\u0300.md"',
    "ab.md": "ab.md",
    "a\ufe0fb.md": '"a\\ufe0fb.md"',
    "a\u3164b.md": '"a\\u3164b.md"',
}


def test_names_that_look_alike():
    for path, read in NAMES.items():
        view = about_a_file("delete_file", None, facts_=(("path", path), ("size", "1")), tool="delete_file")
        question = the_question(view)
        assert facts(question)["File"] == read
        assert question["file"] == {"path": path, "name": read, "there": True}  # the address takes it as it is
        pending = view["pending"]
        assert pending["yes"] == f"Cancella {read}" and pending["leaving"] == f"Il file {read} resterà com'è."
        assert pending["said"] == f"Cancellare {read}: aspetta la tua decisione"
        assert view["waiting"][0]["title"] == f"Cancellare {read}"
        left = about_a_file("delete_file", None, facts_=(("path", path),), answer=Answer.NO)
        assert facts(the_question(left))["File"] == read
    assert len(set(NAMES.values())) == len(NAMES)


def test_the_name_of_a_person_is_not_quoted():
    asked = message_asked(1, 0, "Marta\nRossi", "telegram", "@m", "Ciao", answer=Answer.WAITING)
    view = page(ConversationState("id", True, Limits(8, None, None), (Exchange("r", asked=(asked,)),)))
    assert view["pending"]["said"] == "Messaggio a Marta Rossi: aspetta la tua decisione"


@pytest.mark.parametrize("text", [" ", "  \n\n\t\n", "\u200b"])
@pytest.mark.parametrize(
    ("answer_", "result"),
    [
        (Answer.WAITING, None),
        (Answer.YES, ToolResult("c1", "{}", approved=True)),
        (Answer.NO, ToolResult("c1", "", DENIED)),
    ],
)
def test_a_blank_new_text_is_told(text, answer_, result):
    view = about_a_file(text=text, answer=answer_, result=result)
    told = "Nel nuovo testo non c'è nessun carattere visibile."
    assert (the_question(view)["text"], the_question(view)["text_label"]) == (None, told)
    if answer_ is Answer.WAITING:
        assert view["waiting"][0]["text"] == told


def test_a_run_stopped_by_a_denial_that_no_call_shows_does_not_speak_of_a_message():
    turn = Turn(1, [call("save_note")], [ToolResult("c1", "{}")], None)
    run = AgentRun("r", [turn], "p", StopReason.DENIED, Usage(0, 0), None, None, None)
    state = ConversationState("id", False, Limits(8, 60, 1000), (Exchange("r", turns=(turn,), run=run),))
    assert page(state)["exchanges"][0]["answer"].startswith("Dopo il tuo no ")


def test_no_answer_after_a_file_left_as_it_was_does_not_speak_of_a_message():
    asked = Asked(1, 1, 0, Shown("replace_file", APPUNTI, "x"), Answer.NO)
    exchange = by_hand(bad(call("write_file"), DENIED), reason=StopReason.DENIED, asked=[asked])
    assert exchange["answer"] == "Fatto"
    run = AgentRun("r", [Turn(1, [call("write_file")], [ToolResult("c1", "", DENIED)], None)],
                   "p", StopReason.DENIED, Usage(0, 0), None, None, None)  # fmt: skip
    state = ConversationState("id", False, Limits(8, 60, 1000), (Exchange("r", turns=tuple(run.turns), run=run),))
    assert page(state)["exchanges"][0]["answer"] == (
        "Dopo il tuo no non sono riuscita a scrivere una risposta: qui sotto trovi cosa ho fatto."
    )


# the files of the Workspace, and the documents under an answer

NOW = datetime(2026, 12, 26, 12, 0).astimezone()
FOLDER = Path("/dati/files/local/lavoro")
NO_FILES = {"list": [], "more": False, "problem": None}


@pytest.mark.parametrize(
    ("path", "size", "modified", "text"),
    [
        ("riepilogo.pdf", 24_000, datetime(2026, 12, 26, 10, 32), "PDF, 24 KB, oggi alle 10:32"),
        ("relazioni/marzo.docx", 38_400, datetime(2026, 12, 25, 18, 5), "DOCX, 38 KB, ieri alle 18:05"),
        ("a.pdf", 512, datetime(2026, 12, 24, 23, 59), "PDF, 512 byte, giovedì 24 dicembre 2026, 23:59"),
        ("a.pdf", 1_240_000, datetime(2026, 12, 27, 0, 0), "PDF, 1,2 MB, domenica 27 dicembre 2026, 00:00"),
        ("v1.2/appunti", 0, datetime(2026, 12, 26, 0, 0), "File, 0 byte, oggi alle 00:00"),
    ],
)
def test_a_file_in_words(path, size, modified, text):
    assert words.file_text(path, size, modified.astimezone(), NOW) == text


@pytest.mark.parametrize(
    ("size", "text"),
    [(999, "999 byte"), (1_000, "1 KB"), (999_499, "999 KB"), (999_500, "1 MB"), (20_000_000, "20 MB")],
)
def test_the_size_of_a_file_goes_by_thousands(size, text):
    assert words.file_text("a.pdf", size, NOW, NOW) == f"PDF, {text}, oggi alle 12:00"


def test_a_file_whose_date_no_calendar_holds():
    assert words.file_text("a.pdf", 5, None, NOW) == "PDF, 5 byte, data non indicata"


def files_of(**given):
    return page(ConversationState("id", False, Limits(8, None, None), ()), **given)["files"]


def test_the_files_without_a_workspace():
    assert files_of() == {"folder": None, **NO_FILES}


def test_no_files_yet():
    assert files_of(folder=FOLDER, listing=Listing((), 0)) == {"folder": str(FOLDER), **NO_FILES}


def test_the_files_listed():
    listing = Listing((WorkspaceFile("sub/a\u202eb.pdf", 24_000, NOW), WorkspaceFile("<b>.docx", 5, NOW - timedelta(days=1))), 2)
    assert files_of(folder=FOLDER, listing=listing, now=NOW) == {
        "folder": str(FOLDER),
        "list": [
            {"name": "sub/a b.pdf", "path": "sub/a\u202eb.pdf", "text": "PDF, 24 KB, oggi alle 12:00"},
            {"name": "<b>.docx", "path": "<b>.docx", "text": "DOCX, 5 byte, ieri alle 12:00"},
        ],
        "more": False,
        "problem": None,
    }


def test_more_files_than_those_listed():
    assert files_of(folder=FOLDER, listing=Listing((WorkspaceFile("a.pdf", 5, NOW),), 2))["more"] is True


def test_a_workspace_that_cannot_be_read():
    problem = "Non riesco a leggere la cartella dei file."
    assert files_of(folder=FOLDER) == {"folder": str(FOLDER), **NO_FILES, "problem": problem}


def test_a_workspace_read_in_part_shows_what_there_is_and_says_so():
    shown = files_of(folder=FOLDER, listing=Listing((WorkspaceFile("a.pdf", 5, NOW),), 1, partial=True))
    assert [file["path"] for file in shown["list"]] == ["a.pdf"]
    assert shown["problem"] == "Non riesco a leggere una parte della cartella dei file: qui può mancare qualcosa."


def created(path, id="c1"):
    return ok(call("crea_documento", {"markdown": "# A", "formato": "pdf", "nome": "a"}, id), path)


def documents_of(exchange, there=lambda path: True):
    return page(ConversationState("id", False, Limits(8, None, None), (exchange,)), there=there)["exchanges"][0]["documents"]


def document(path, there=True):
    return {"name": path, "path": path, "there": there}


def test_the_documents_of_a_request_once_each():
    exchange = ended(created("b.pdf"), created("sub/a.pdf"), created("b.pdf"), ok(call("save_note"), '"c.pdf"'))
    assert documents_of(exchange) == [document("b.pdf"), document("sub/a.pdf")]


def test_a_document_no_longer_there():
    exchange = ended(created("a.pdf"), created("b.pdf"))
    assert documents_of(exchange, lambda path: path == "b.pdf") == [document("a.pdf", there=False), document("b.pdf")]


def test_the_documents_of_a_request_in_progress_or_failed_later():
    call_, result = created("a.pdf")
    turns = (Turn(1, [call_], [result], None),)
    in_progress = Exchange("Richiesta", turns=turns, current=(Outcome(*created("b.pdf")),))
    failed = Exchange("Richiesta", turns=turns, failure=Failure(Fault.UNEXPECTED, "RuntimeError"))
    assert documents_of(in_progress) == [document("a.pdf"), document("b.pdf")]
    assert documents_of(failed) == [document("a.pdf")]


def test_the_step_of_a_document():
    (step,) = by_hand(created("riepilogo.pdf"))["steps"]
    assert step == {"status": "done", "text": "Ha creato il documento riepilogo.pdf", "detail": None}


def test_a_document_not_created_is_told_by_its_step_alone():
    why = 'the name is already there, and nothing is replaced: choose another one, not "a.pdf"'
    exchange = by_hand(bad(call("crea_documento"), why))
    assert exchange["steps"] == [{"status": "failed", "text": "Documento non creato", "detail": why}]
    assert exchange["documents"] == []


# the headings of a table under a source


HEADINGS = ("Modalità", "VB-10", "VB-10 X")
ROW = "| Tour | 95 km | 115 km |"
TABLE = f"La batteria dura quattro ore.\n\n| {' | '.join(HEADINGS)} |\n|---|---|---|\n{ROW}"


def sources(answer_, text=TABLE):
    segment = {"id": "scheda.md#0", "source": "scheda.md", "date": "2025-05-12", "text": text}
    search = call("search_docs", {"query": "autonomia"})
    return by_hand(ok(search, json.dumps({"segments": [segment]})), final=answer_, message=answer_)["sources"]


def test_the_headings_of_a_table_are_told_as_columns():
    assert words.columns(HEADINGS) == "Colonne: Modalità, VB-10, VB-10 X"
    assert words.columns(()) is None


def test_a_row_quoted_without_its_headings_has_them_under_it():
    [source] = sources(f"«{ROW}» [scheda.md#0]")
    assert source["holds"] and source["columns"] == "Colonne: Modalità, VB-10, VB-10 X"


@pytest.mark.parametrize("quoted", [TABLE.split("\n\n")[1], "La batteria dura quattro ore"])
def test_no_columns_when_the_headings_are_quoted_or_there_is_no_table(quoted):
    [source] = sources(f"«{quoted}» [scheda.md#0]")
    assert source["holds"] and source["columns"] is None


def test_no_columns_under_a_citation_not_verified():
    [source] = sources("«| Tour | 1 km | 2 km |» [scheda.md#0]")
    assert not source["holds"] and source["columns"] is None


def test_what_cannot_be_seen_in_a_heading_is_shown():
    [source] = sources(f"«{ROW}» [scheda.md#0]", TABLE.replace("VB-10 X", "VB-10\u202eX"))
    assert source["columns"] == visible_only("Colonne: Modalità, VB-10, VB-10\u202eX")
    assert "\u202e" not in source["columns"]


# the Modes in the settings


def configured(tmp_path, **changes):
    """The settings of nobody: the Modes and the Skills that ship, unless the test has its own."""
    return replace(load_settings(environ={}, env_file=tmp_path / "none"), **changes)


def cards_of(settings, name="personal"):
    mode = open_mode(settings, name)
    return settings_of(mode, list_modes(settings), settings)


def test_two_cards_with_the_manner_and_the_skills_of_each_mode(tmp_path):
    shown_ = cards_of(configured(tmp_path))
    assert shown_["mode"] == "Personale"
    first, second = shown_["cards"]
    assert (first["key"], first["name"], first["in_use"], first["problem"]) == ("personal", "Personale", True, None)
    assert first["manner"] == "Ti dà del tu, risponde breve e pensa alle cose di ogni giorno."
    assert first["skills"] == [
        {"name": "Diario", "text": "Ti fa qualche domanda e scrive la pagina di oggi."},
        {"name": "Lista della spesa", "text": "Da una ricetta e dal numero di persone, divisa per reparto."},
    ]
    assert (second["name"], second["in_use"]) == ("Professionale", False)
    assert second["manner"] == "Ti dà del lei, mette prima decisioni, scadenze e prossimi passi."
    assert [s["name"] for s in second["skills"]] == ["Resoconto di riunione", "Sintesi di un documento"]
    json.dumps(shown_)


def test_a_configured_identity_is_the_manner_of_every_mode(tmp_path):
    identity = tmp_path / "io.md"
    identity.write_text("Sei IRIS.", encoding="utf-8")
    cards = cards_of(configured(tmp_path, identity_path=identity))["cards"]
    assert [c["manner"] for c in cards] == [str(identity)] * 2


def test_the_card_in_use_comes_first_then_ours_then_the_others_by_name(tmp_path, monkeypatch):
    modes, _ = own_folders(monkeypatch, tmp_path)
    identity = tmp_path / "io.md"
    identity.write_text("Sei IRIS.", encoding="utf-8")
    for name in ("zaino", "professional", "auto", "personal"):
        write_mode(modes, name, identity=str(identity))
    settings = configured(tmp_path)
    assert [c["key"] for c in cards_of(settings)["cards"]] == ["personal", "professional", "auto", "zaino"]
    assert [c["key"] for c in cards_of(settings, "zaino")["cards"]] == ["zaino", "personal", "professional", "auto"]


def test_a_mode_of_ones_own_is_told_as_its_files_say(tmp_path, monkeypatch):
    modes, skills = own_folders(monkeypatch, tmp_path)
    identity = tmp_path / "viaggio.md"
    identity.write_text("Sei IRIS in viaggio.", encoding="utf-8")
    write_skill(skills, "valigia", description="Prepara\u202ela valigia.")
    write_mode(modes, "personal", identity=str(identity))
    write_mode(modes, "viaggio", identity=str(identity), skills=["valigia"])
    card = cards_of(configured(tmp_path))["cards"][1]
    assert (card["name"], card["manner"]) == ("viaggio", str(identity))
    assert card["skills"] == [{"name": "valigia", "text": "Prepara la valigia."}]


def test_a_mode_that_cannot_be_read_says_why_and_hides_no_other(tmp_path, monkeypatch):
    modes, _ = own_folders(monkeypatch, tmp_path)
    identity = tmp_path / "io.md"
    identity.write_text("Sei IRIS.", encoding="utf-8")
    write_mode(modes, "personal", identity=str(identity))
    (modes / "professional.toml").write_text("other = 1", encoding="utf-8")
    first, broken = cards_of(configured(tmp_path))["cards"]
    assert first["problem"] is None
    assert (broken["name"], broken["in_use"], broken["skills"]) == ("Professionale", False, [])
    assert broken["problem"] == "Non si può usare. modes/professional.toml: other: unknown key"


@pytest.mark.parametrize("content", ["other = 1", None])
def test_the_card_in_use_stays_when_its_file_is_broken_or_gone(tmp_path, monkeypatch, content):
    modes, _ = own_folders(monkeypatch, tmp_path)
    identity = tmp_path / "io.md"
    identity.write_text("Sei IRIS.", encoding="utf-8")
    path = write_mode(modes, "personal", identity=str(identity))
    settings = configured(tmp_path)
    held = open_mode(settings)
    path.unlink() if content is None else path.write_text(content, encoding="utf-8")
    (card,) = settings_of(held, list_modes(settings), settings)["cards"]
    assert (card["name"], card["in_use"], card["problem"]) == ("Personale", True, None)


@pytest.mark.parametrize(
    ("configured_mode", "sentence"),
    [
        (None, "La scelta vale dalla prossima richiesta, anche in questa conversazione, e resta quando riapri IRIS. "
               "Memoria, note e conferme non cambiano."),
        ("personal", "Se riapri IRIS allo stesso modo, parte in modalità Personale: lo dicono le opzioni o la "
                     "configurazione, che valgono più di questa scelta."),
    ],
)  # fmt: skip
def test_the_settings_say_until_when_the_choice_holds(tmp_path, configured_mode, sentence):
    settings = configured(tmp_path, mode=configured_mode)
    assert cards_of(settings, "professional")["lasting"] == sentence


@pytest.mark.parametrize(
    ("way", "title", "cost", "line"),
    [
        (ExtractMode.VISUAL, "Lette dal modello", "a pagamento", "IRIS_RULED_TABLES=text"),
        (ExtractMode.TEXT, "Lette su questo computer", "gratis", "IRIS_RULED_TABLES=visual"),
    ],
)
def test_the_settings_say_how_the_tables_are_read(tmp_path, way, title, cost, line):
    tables = cards_of(configured(tmp_path, ruled_tables=way))["tables"]
    assert tables["title"] == title and cost in tables["text"] and line in tables["text"]


# the line where the Mode changes


def changes(*modes):
    exchanges = tuple(Exchange("Richiesta", mode=mode) for mode in modes)
    state = ConversationState("id", True, Limits(8, None, None), exchanges)
    return [e["mode_changed"] for e in page(state)["exchanges"]]


def test_the_line_is_above_the_request_where_the_mode_changes():
    assert changes("personal", "personal", "professional", "professional") == [None, None, "Professionale", None]
    assert changes("professional", "personal", "viaggio") == [None, "Personale", "viaggio"]


def test_there_is_no_line_beside_a_request_without_a_mode():
    assert changes(None, "personal") == [None, None]
    assert changes("personal", None, "professional") == [None, None, None]


# the step of a Skill


@pytest.mark.parametrize(
    "arguments", [{"name": "shopping-list"}, {"name": "shopping-list", "resource": "reparti.md"}]
)
def test_a_skill_loaded_is_told_by_its_name_and_its_text_is_not_shown(arguments):
    exchange = by_hand(ok(call("load_skill", arguments), "Passo uno."))
    assert exchange["steps"] == [
        {"status": "done", "text": "Ha caricato le istruzioni di «Lista della spesa»", "detail": None}
    ]


@pytest.mark.parametrize(
    ("arguments", "text"),
    [
        ({"name": "valigia"}, "Istruzioni di «valigia» non caricate"),
        ("not json", "Istruzioni non caricate"),
    ],
)
def test_a_skill_that_was_not_loaded_is_told_so(arguments, text):
    (step,) = by_hand(bad(call("load_skill", arguments), "no skill"))["steps"]
    assert (step["status"], step["text"], step["detail"]) == ("failed", text, "no skill")


# the Plan of a request, the files under an answer and the steps of the file Tools

PLANNED = [("Leggo gli appunti", "DONE"), ("Scrivo il riepilogo", "IN_PROGRESS"), ("Avviso  Marta", "PENDING")]


def planned(*steps, id="c1"):
    todos = {"todos": [{"text": text, "status": status} for text, status in steps]}
    return ok(call("write_todos", todos, id), '{"changed": "plan.md"}')


def test_the_plan_of_a_request():
    assert by_hand(planned(*PLANNED))["plan"] == {
        "title": "Piano, 1 passo su 3 fatto",
        "steps": [
            {"text": "Leggo gli appunti", "status": "done", "said": "fatto"},
            {"text": "Scrivo il riepilogo", "status": "in_progress", "said": "in corso"},
            {"text": "Avviso  Marta", "status": "pending", "said": "da fare"},
        ],
    }


def test_the_plan_is_the_last_one_written():
    done = [(text, "DONE") for text, _ in PLANNED]
    refused = bad(call("write_todos", {"todos": [{"text": "Altro", "status": "DONE"}]}, "c3"))
    exchange = by_hand(planned(*PLANNED), planned(*done, id="c2"), refused)
    assert exchange["plan"]["title"] == "Piano, 3 passi su 3 fatti"
    assert exchange["steps"][-1]["text"] == "Piano non scritto"


def test_no_plan_when_it_was_not_written():
    exchange = by_hand(bad(call("write_todos", {"todos": []})))
    assert exchange["plan"] is None and texts(exchange) == ["Piano non scritto"]
    assert by_hand()["plan"] is None


def test_the_plan_of_the_turn_in_progress():
    exchange = Exchange("r", current=(Outcome(*planned(("Uno", "PENDING"))),))
    (shown_,) = page(ConversationState("i", True, Limits(8, None, None), (exchange,)))["exchanges"]
    assert not shown_["ended"] and shown_["plan"]["title"] == "Piano, 0 passi su 1 fatti"


def test_invisible_characters_of_a_step_of_the_plan_become_spaces():
    (step,) = by_hand(planned(("a\u200bb", "DONE")))["plan"]["steps"]
    assert step["text"] == visible_only("a\u200bb")


FILE_STEPS = [
    ("ls", {}, "entries", "Ha elencato i file", "Non ha elencato i file", "Elenco dei file non riuscito"),
    ("ls", {"path": "note"}, "entries", "Ha elencato i file in note", "Non ha elencato i file in note",
     "Elenco dei file in note non riuscito"),
    ("glob", {"pattern": "*.md"}, "a.md", "Ha cercato i file «*.md»", "Non ha cercato i file «*.md»",
     "Ricerca dei file «*.md» non riuscita"),
    ("grep", {"text": "gas", "path": "a.md"}, "a.md:1: gas", "Ha cercato «gas» nei file di a.md",
     "Non ha cercato «gas» nei file di a.md", "Ricerca di «gas» nei file di a.md non riuscita"),
    ("grep", {"text": "gas"}, "a.md:1: gas", "Ha cercato «gas» nei file", "Non ha cercato «gas» nei file",
     "Ricerca di «gas» nei file non riuscita"),
    ("read_file", {"path": "a.md"}, "text", "Ha letto a.md", "Non ha letto a.md", "Lettura di a.md non riuscita"),
    ("write_file", {"path": "a.md", "content": "x"}, '{"created": "a.md"}', "Ha creato a.md",
     "Non ha scritto a.md", "Scrittura di a.md non riuscita"),
    ("write_file", {"path": "a.md", "content": "x"}, '{"replaced": "a.md"}', "Ha sostituito a.md",
     "Non ha scritto a.md", "Scrittura di a.md non riuscita"),
    ("edit_file", {"path": "a.md", "old": "x", "new": "y"}, '{"changed": "a.md"}', "Ha modificato a.md",
     "Non ha modificato a.md", "Modifica di a.md non riuscita"),
    ("delete_file", {"path": "a.md"}, '{"deleted": "a.md"}', "Ha cancellato a.md", "Non ha cancellato a.md",
     "Cancellazione di a.md non riuscita"),
    ("write_todos", {"todos": []}, '{"created": "plan.md"}', "Ha scritto il piano in plan.md",
     "Non ha scritto il piano", "Piano non scritto"),
    ("crea_documento", {"markdown": "# A", "formato": "pdf", "nome": "a"}, "a.pdf", "Ha creato il documento a.pdf",
     "Non ha scritto il documento a.pdf", "Documento a.pdf non creato"),
]


@pytest.mark.parametrize(("tool", "arguments", "content", "done", "denied", "failed"), FILE_STEPS)
def test_a_step_of_each_file_tool(tool, arguments, content, done, denied, failed):
    asked_ = call(tool, arguments)
    assert texts(by_hand(ok(asked_, content))) == [done]
    assert texts(by_hand(bad(asked_, DENIED))) == [denied]
    assert texts(by_hand(bad(asked_))) == [failed]


@pytest.mark.parametrize("tool", sorted({row[0] for row in FILE_STEPS}))
@pytest.mark.parametrize("arguments", ["{not json", "[]", '{"path": 5, "pattern": null, "text": [], "nome": 1}'])
def test_unreadable_arguments_of_a_file_tool_never_break_the_page(tool, arguments):
    for step in (ok(call(tool, arguments)), bad(call(tool, arguments)), bad(call(tool, arguments), DENIED)):
        exchange = by_hand(step)
        assert exchange["steps"][0]["text"] and exchange["plan"] is None


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("read_file", {"path": "a" * 5000}),
        ("glob", {"pattern": "a" * 5000}),
        ("crea_documento", {"markdown": "# A", "formato": "pdf", "nome": "a" * 5000}),
        ("load_skill", {"name": "a" * 5000}),
        ("search_web", {"query": "a" * 5000}),
        ("read_document", {"path": "a" * 5000}),
    ],
)
def test_a_step_that_did_not_happen_cuts_a_very_long_argument_of_the_model(tool, arguments):
    for step in (bad(call(tool, arguments)), bad(call(tool, arguments), DENIED)):
        (told,) = texts(by_hand(step))
        assert len(told) < 300
        if told.count("a" * 20):  # a sentence that names it says that it is cut
            assert "…" in told


def test_a_replaced_document_is_not_told_as_created():
    replaced = call("crea_documento", {"markdown": "# A", "formato": "pdf", "nome": "a"})
    exchange = by_hand((replaced, ToolResult("c1", "a.pdf", approved=True)))
    assert texts(exchange) == ["Ha sostituito il documento a.pdf"]
    assert [d["name"] for d in exchange["documents"]] == ["a.pdf"]


def test_a_file_is_named_in_its_steps_and_under_the_answer_as_in_its_question():
    exchange = by_hand(ok(call("write_file", {"path": " a.md"}), '{"created": " a.md"}'))
    assert texts(exchange) == ['Ha creato " a.md"']
    assert exchange["documents"] == [{"name": '" a.md"', "path": " a.md", "there": False}]
    read = by_hand(ok(call("read_document", {"path": "allegati/a\nb.pdf"}), "{}"))
    assert texts(read) == ['Ha letto "a\\nb.pdf"']


def done_to(what, path, id):
    tool = {"created": "write_file", "replaced": "write_file", "changed": "edit_file", "deleted": "delete_file"}[what]
    return ok(call(tool, {"path": path}, id), json.dumps({what: path}))


def under(*steps):
    return [d["name"] for d in by_hand(*steps)["documents"]]


def test_the_files_under_an_answer():
    steps = (
        planned(("Uno", "DONE")),
        done_to("created", "bozza.md", "1"),
        done_to("changed", "appunti.md", "2"),
        done_to("deleted", "bozza.md", "3"),
        done_to("changed", "appunti.md", "4"),
        ok(call("read_file", {"path": "letto.md"}, "5"), "text"),
        bad(call("write_file", {"path": "no.md"}, "6")),
    )
    assert under(*steps) == ["appunti.md"]
    assert under(*steps, done_to("created", "bozza.md", "7")) == ["appunti.md", "bozza.md"]
    assert under(done_to("replaced", "a.md", "1")) == ["a.md"]
