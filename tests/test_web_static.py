"""The files of the page: served with the right types, nothing from outside, no text as markup."""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from iris import demo_pagina
from iris.harness.scripted import ScriptedProvider
from iris.harness.turn_controller import TurnController
from iris.live_conversation import LiveConversation
from iris.schemas.context import ContextPolicy
from iris.web import server
from iris.web.server import create_app

STATIC = Path(server.__file__).parent / "static"
SCHEME = re.compile(rb"https?:", re.IGNORECASE)
OUTSIDE = re.compile(rb"https?:|//\S", re.IGNORECASE)  # a comment of the script has a space
MARKUP = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(")


class Tags(HTMLParser):
    """The tags of a document with their attributes, and the text inside `script` and `style`."""

    def __init__(self, document: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.code = ""
        self.texts: list[str] = []
        self.feed(document)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        if self.cdata_elem in ("script", "style"):
            self.code += data.strip()
        elif data.strip():
            self.texts.append(data.strip())


@pytest.fixture
def client() -> TestClient:
    live = LiveConversation(
        ScriptedProvider([]),
        "You are IRIS.",
        policy=ContextPolicy(),
        controller=TurnController(),
        spawn=lambda job: job(),
    )
    return TestClient(create_app(live, 8700), base_url="http://localhost:8700")


@pytest.fixture
def start() -> Tags:
    return Tags((STATIC / "index.html").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("path", "kinds"),
    [
        ("/", {"text/html"}),
        ("/static/app.js", {"text/javascript", "application/javascript"}),
        ("/static/style.css", {"text/css"}),
        ("/static/fonts/SchibstedGrotesk.ttf", {"font/ttf", "font/sfnt"}),
    ],
)
def test_files_are_served_with_their_type(client, path, kinds):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].partition(";")[0] in kinds


def test_page_asks_only_its_own_server_and_gets_every_file(client, start):
    addresses = [a[k] for _, a in start.tags for k in ("src", "href") if k in a]
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    addresses += re.findall(r"url\([\"']?([^\"')]+)", style)
    assert {"/static/app.js", "/static/style.css", "/static/fonts/SchibstedGrotesk.ttf"} <= set(
        addresses
    )
    for address in addresses:
        assert address.startswith("/static/")
        assert client.get(address).status_code == 200


def test_no_file_names_an_outside_address():
    files = [f for f in STATIC.rglob("*") if f.is_file() and f.name != "OFL.txt"]
    assert {"index.html", "app.js", "style.css"} <= {f.name for f in files}
    # In the bytes of the font two slashes may meet by chance.
    pattern = {".ttf": SCHEME}
    found = [f.name for f in files if pattern.get(f.suffix, OUTSIDE).search(f.read_bytes())]
    assert found == []


@pytest.mark.parametrize(
    "line",
    [
        b"fetch('//localhost/x')",
        b"fetch('//127.0.0.1/x')",
        b"url(//cdn.example/x)",
        b"src='//[::1]/x'",
        b"HTTPS://example.com",
    ],
)
def test_outside_addresses_are_recognised(line):
    assert OUTSIDE.search(line)
    assert not OUTSIDE.search(b"let a = 1; // a comment")


def test_script_never_turns_text_into_markup():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert [name for name in MARKUP if name in script] == []


def test_page_holds_nothing_the_policy_refuses(start):
    assert start.code == ""
    assert "style" not in {tag for tag, _ in start.tags}
    attributes = {name for _, attrs in start.tags for name in attrs}
    assert [name for name in attributes if name == "style" or name.startswith("on")] == []
    assert all("src" in attrs for tag, attrs in start.tags if tag == "script")


def test_examples_are_requests_the_demo_can_pursue(start):
    examples = (
        "Cerca una ricetta e salvala in una nota",
        "Ricordami di chiamare il dentista",
        "Scrivi a Marta che arrivo alle 8",
    )
    assert [text for text in start.texts if text in demo_pagina.REQUESTS] == list(examples)


def test_page_holds_the_words_of_the_column_and_of_a_new_conversation(start):
    words = " ".join(start.texts)
    for text in (
        "Questa conversazione",
        "Simulato, non conservato",
        "Messaggi inviati",
        "Promemoria",
        "Note",
        "Non fatto",
        "Qui trovi note, promemoria e messaggi di questa conversazione.",
        "Apri",
        "Chiudi",
        "Nuova conversazione",
        "Ricominciare da zero? Messaggi, note e promemoria di questa conversazione andranno persi.",
        "Ricomincia",
        "Annulla",
    ):
        assert text in words


def test_a_new_conversation_with_no_answer_is_told_wherever_the_person_looks(start):
    """With the sheet open on a phone the messages are not above the notice."""
    words = (
        "Non so se la nuova conversazione è iniziata: guarda se ci sono ancora i messaggi di prima."
    )
    assert words in start.texts


def test_dialog_starts_closed_on_the_harmless_choice(start):
    assert [attrs.get("open", "closed") for tag, attrs in start.tags if tag == "dialog"] == ["closed"]
    focused = [attrs for _, attrs in start.tags if "autofocus" in attrs]
    assert [attrs.get("id") for attrs in focused] == ["cancel"]


def test_sheet_starts_closed(start):
    bars = [attrs for _, attrs in start.tags if "aria-expanded" in attrs]
    assert [bar["aria-expanded"] for bar in bars] == ["false"]
    assert bars[0]["aria-controls"] in {attrs.get("id") for _, attrs in start.tags}


def test_page_holds_the_words_of_a_message_waiting_for_the_person(start):
    """The words around the message are the page's; names, addresses and the button come from the state."""
    words = " ".join(start.texts) + " " + " ".join(
        value for _, attrs in start.tags for name, value in attrs.items() if name.startswith("data-") and value
    )
    for text in (
        "Invio questo messaggio?",
        "Non inviare",
        "Dettagli",
        "Prima decidi sul messaggio in attesa",
        "Aspetta te · IRIS",
        "aspetta la tua decisione",
    ):
        assert text in words
    assert "Da questa pagina non è ancora possibile approvare gli invii." not in words


def test_script_answers_a_message_and_reads_no_unsent_list():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "/api/decisions" in script
    assert ".unsent" not in script and "unsent" not in script


def test_confirmation_says_the_message_waiting_will_not_be_sent():
    """The line is part of the dialog's label, hidden until a message waits; the name comes from the state."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    dialog = re.search(r"<dialog[^>]*>(.*?)</dialog>", document, re.DOTALL).group(1)
    label = re.search(r'<div id="question">(.*?)</div>', dialog, re.DOTALL).group(1)
    line = re.search(r'<p class="leaving" hidden>(.*?)</p>', label, re.DOTALL).group(1)
    named = re.sub(r'<span class="name"></span>', "Marta Rossi", line)
    assert named == "Il messaggio a Marta Rossi in attesa non verrà inviato."


def test_a_message_box_can_hold_the_focus_its_buttons_leave():
    """After a decision the buttons go: the keyboard stays on the box, which shows the outcome."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    message = re.search(r'<template id="message">\s*<section ([^>]*)>', document).group(1)
    assert 'tabindex="-1"' in message


def test_steps_of_a_turn_in_progress_come_before_its_pending_call():
    """What the Turn already did is shown above the message waiting for the person (Rest of the request)."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    exchange = re.search(r'<template id="exchange">(.*?)</template>', document, re.DOTALL).group(1)
    assert exchange.index('class="steps"') < exchange.index('class="asked"')
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "folded.after(steps)" not in script  # a Turn in progress puts its steps back above the Pending call


def test_an_answer_to_a_conversation_already_ended_is_told():
    """The new Conversation holds no trace of the message: only a notice can say what came of the answer.

    It speaks of the answer alone: another page may have sent the message before starting again.
    """
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    notice = re.search(r'<p class="alert" data-refusal="decide-closed" hidden>(.*?)</p>', document)
    assert notice and notice.group(1) == (
        "Con la tua risposta non è stato inviato niente: la conversazione che vedevi era già finita. "
        "Qui sopra c'è quella aperta ora."
    )
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    decide = re.search(r"async function decide\(.*?\n}", script, re.DOTALL).group(0)
    assert 'drawRefusal("decide-closed")' in decide


def test_a_message_waiting_is_told_by_conversation_and_number():
    """The numbers start again from 1 with each server: alone they do not tell a new Pending call from an old one."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    body = re.search(r"function drawPending\(waiting\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    assert "`${conversation} ${pending.number}`" in body
    assert "told = pending.number" not in body


def test_a_message_just_shown_cannot_be_answered_yet():
    """It may appear under the pointer of a double click on the one before: one yes approves only the call shown."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert int(re.search(r"const NOTICING = (\d+);", script).group(1)) >= 900  # the slowest double click
    assert "const canDecide = () => online && !sending && noticing === null;" in script
    pending = re.search(r"function drawPending\(waiting\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    new = re.search(r"if \(key && key !== told\) \{(.*?)\n  \}", pending, re.DOTALL).group(1)
    assert "holdAnswers();" in new
    decide = re.search(r"async function decide\(.*?\n}", script, re.DOTALL).group(0)
    assert "if (!canDecide()) return;" in decide


def test_a_message_just_shown_can_be_answered_after_a_while():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    hold = re.search(r"function holdAnswers\(\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    assert "clearTimeout(noticing);" in hold  # a message shown meanwhile gets its whole time
    ended = re.search(r"noticing = setTimeout\(\(\) => \{(.*?)\n  \}, NOTICING\);", hold, re.DOTALL).group(1)
    assert [line.strip() for line in ended.strip().splitlines()] == ["noticing = null;", "drawControls();"]


def test_a_message_uncovered_cannot_be_answered_yet():
    """The second tap on what covered it, the sheet or the confirmation, falls where its answers now are."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    hold = re.search(r"function holdAnswers\(\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    assert re.search(r"NOTICING\);\s+drawControls\(\);$", hold)  # disabled at once, not at the next update
    sheet = re.search(r"function setSheet\(open\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    assert "if (closing) holdAnswers();" in sheet
    closed = re.search(r'dialog\.addEventListener\("close", \(\) => \{(.*?)\n\}\);', script, re.DOTALL).group(1)
    assert "holdAnswers();" in closed


def test_both_answers_look_disabled_while_they_are():
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    rule = re.search(r"\.decide button:disabled[^{]*\{(.*?)\}", style)
    assert rule and "color:var(--soft);" in rule.group(1)
    assert rule.start() > style.index(".decide button:hover")  # the pointer on it does not light it up


def test_the_sheet_closes_where_the_page_stops_showing_it():
    """A rotated phone or a widened window uncovers the message waiting, and closing the sheet holds its answers."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    [narrow] = re.findall(r"@media (\(max-width:\d+px\)) \{", style)
    assert f'matchMedia("{narrow}").addEventListener("change", () => setSheet(false));' in script
