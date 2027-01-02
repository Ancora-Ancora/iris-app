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
from tests.modes import a_mode

STATIC = Path(server.__file__).parent / "static"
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
        a_mode("You are IRIS."),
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
        ("/static/shell.js", {"text/javascript", "application/javascript"}),
        ("/static/theme.js", {"text/javascript", "application/javascript"}),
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
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    addresses += [f"/static/{name}" for name in re.findall(r'from "\./([^"]+)"', script)]
    files = {f"/static/{f.name}" for f in STATIC.iterdir()} - {"/static/index.html"}
    assert files == {a for a in addresses if not a.startswith("#")}
    for address in files:
        assert address.startswith("/static/")
        assert client.get(address).status_code == 200


def test_no_file_names_an_outside_address():
    files = [f for f in STATIC.rglob("*") if f.is_file()]
    assert {f.name for f in files} == {"index.html", "app.js", "shell.js", "theme.js", "style.css"}
    assert [f.name for f in files if OUTSIDE.search(f.read_bytes())] == []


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


@pytest.mark.parametrize("name", ["app.js", "shell.js", "theme.js"])
def test_script_never_turns_text_into_markup(name):
    script = (STATIC / name).read_text(encoding="utf-8")
    assert [word for word in MARKUP if word in script] == []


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


def test_page_holds_the_words_of_the_views_and_of_a_new_conversation(start):
    words = " ".join(start.texts)
    for text in (
        "Niente ti aspetta",
        "Note e promemoria sono salvati su questo computer.",
        "L'invio è simulato: nessun messaggio parte davvero.",
        "Prima di questa conversazione",
        "Quello che IRIS sa di te è salvato su questo computer. Quando serve a risponderti, arriva anche al modello. Con una chiave OpenAI i ricordi arrivano anche a OpenAI, che serve a ritrovarli per significato.",
        "Qui troverai quello che IRIS ricorda di te.",
        "Inviati",
        "Non inviati",
        "Promemoria",
        "Note",
        "Non salvati",
        "Nessuna conversazione salvata: la prima comincia scrivendo a IRIS.",
        "Lasciare questa conversazione? IRIS sta ancora lavorando all'ultima richiesta, che andrà persa. "
        "Non sono riuscita a salvarla: i messaggi andranno persi. È salvata: la ritrovi nel menu.",
        "Non riesco a salvare questa conversazione. Riproverò alla prossima risposta.",
        "Lascia",
        "Annulla",
    ):
        assert text in words


# the menu, the views and the theme


def menu_of(document: str) -> str:
    return re.search(r'<nav id="menu".*?</nav>', document, re.DOTALL).group(0)


def test_menu_has_the_entries_of_the_reference_in_order():
    menu = Tags(menu_of((STATIC / "index.html").read_text(encoding="utf-8"))).texts
    missing = "Non ancora disponibile"
    assert [text for text in menu if text not in ("IRIS", missing, "Sistema")] == [
        "Nuova conversazione", "In attesa",
        "Lavoro", "Attività", "Pianificazioni", "Webhook",
        "Dati", "Archivio", "Posta in uscita", "Memoria", "Conoscenza", "File",
        "Controllo", "Esecuzioni", "Sicurezza", "Valutazioni", "Laboratorio",
        "Conversazioni", "Nessuna conversazione salvata: la prima comincia scrivendo a IRIS.",
        "Operatore", "Impostazioni", "Impostazioni", "Tema", "Esci",  # the second until the Modes are known
    ]  # fmt: skip


def test_entries_not_yet_available_say_so_and_cannot_be_chosen():
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    off = re.findall(r'<span class="([^"]*\boff\b[^"]*)" title="([^"]*)">(.*?)</span></span>', document)
    assert len(off) == 8 and not any("Allega" in inside for _, _, inside in off)
    assert any("Impostazioni" in inside for _, _, inside in off)
    assert {title for _, title, _ in off} == {"Non ancora disponibile"}
    for _, _, inside in off:
        assert '<span class="sr">Non ancora disponibile' in inside
        assert "<a" not in inside and "<button" not in inside and "tabindex" not in inside


def test_every_entry_that_leads_to_a_view_has_one(start):
    views = [attrs["data-view"] for _, attrs in start.tags if "data-view" in attrs]
    entries = [(attrs["data-entry"], attrs["href"]) for _, attrs in start.tags if "data-entry" in attrs]
    assert views == ["", "attesa", "archivio", "posta", "memoria", "conoscenza", "file", "esecuzioni", "valutazioni",
                     "impostazioni"]  # fmt: skip
    assert sorted(name for name, _ in entries) == sorted(views)
    assert all(href == f"#{name}" for name, href in entries)
    assert all(attrs.get("data-title") for _, attrs in start.tags if "data-view" in attrs)


def test_theme_is_set_before_the_body_is_drawn():
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    head = document[: document.index("</head>")]
    assert '<script src="/static/theme.js"></script>' in head  # neither a module nor deferred


def colours(theme: str) -> dict[str, str]:
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    selector = {"light": ":root", "dark": ":root[data-theme=dark]"}[theme]
    block = re.search(r"^" + re.escape(selector) + r" \{(.*?)\}", style, re.DOTALL | re.MULTILINE).group(1)
    return dict(re.findall(r"--([\w-]+):(#[0-9a-f]{3,6})", block))


def luminance(colour: str) -> float:
    digits = colour[1:] if len(colour) == 7 else "".join(d * 2 for d in colour[1:])
    channels = [int(digits[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize(
    ("text", "ground"),
    [
        *((text, ground) for text in ("ink", "soft") for ground in ("ground", "side", "sheet", "pale", "wait-pale")),
        ("dim", "side"), ("dim", "sheet"),
        ("bad", "ground"), ("bad", "sheet"), ("bad", "pale"),
        ("iris", "sheet"), ("on-iris", "iris"), ("on-iris", "iris-hover"), ("on-wait", "wait"), ("on-mark", "stem"), ("on-mark", "bad"),
        ("off-ink", "off"),
    ],
)  # fmt: skip
def test_text_can_be_read_in_both_themes(theme, text, ground):
    named = colours(theme)
    light, dark = sorted((luminance(named[text]), luminance(named[ground])), reverse=True)
    assert (light + 0.05) / (dark + 0.05) >= 4.5


def test_both_themes_name_the_same_colours():
    assert colours("light").keys() == colours("dark").keys()


def test_only_the_theme_and_the_menu_are_kept_in_the_browser():
    scripts = {name: (STATIC / name).read_text(encoding="utf-8") for name in ("app.js", "shell.js", "theme.js")}
    assert "localStorage" not in scripts["app.js"] + scripts["shell.js"]
    assert "sessionStorage" not in "".join(scripts.values()) and "indexedDB" not in "".join(scripts.values())
    assert set(re.findall(r'\bkeep\("(\w+)"', scripts["shell.js"] + scripts["theme.js"])) == {"theme", "menu"}


def test_a_new_conversation_with_no_answer_is_told_wherever_the_person_looks(start):
    """The notice stands by itself: it does not say where the messages are."""
    assert "Non so se la conversazione è cambiata: guarda quale vedi qui sopra." in start.texts


def test_dialog_starts_closed_on_the_harmless_choice(start):
    assert [attrs.get("open", "closed") for tag, attrs in start.tags if tag == "dialog"] == ["closed"]
    focused = [attrs for _, attrs in start.tags if "autofocus" in attrs]
    assert [attrs.get("id") for attrs in focused] == ["cancel"]


def test_menu_starts_closed_on_a_phone(start):
    [button] = [attrs for _, attrs in start.tags if "aria-expanded" in attrs]
    assert button["aria-expanded"] == "false" and button["aria-controls"] == "menu"
    assert button["aria-label"] == "Apri il menu"
    assert button["data-marked-label"] == "Apri il menu: qualcosa ti aspetta"


def test_page_holds_the_words_of_a_message_waiting_for_the_person(start):
    """The title of a page that waits is its own; every sentence about what waits comes from the state."""
    words = " ".join(start.texts) + " " + " ".join(
        value for _, attrs in start.tags for name, value in attrs.items() if name.startswith("data-") and value
    )
    for text in (
        "Dettagli",
        "Aspetta te · IRIS",
    ):
        assert text in words
    assert "Da questa pagina non è ancora possibile approvare gli invii." not in words


def test_script_answers_a_message_and_reads_no_unsent_list():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "/api/decisions" in script
    assert ".unsent" not in script and "unsent" not in script


def test_confirmation_says_what_becomes_of_what_waits():
    """The line is part of the dialog's label, hidden until something waits; the sentence comes from the state."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    dialog = re.search(r"<dialog[^>]*>(.*?)</dialog>", document, re.DOTALL).group(1)
    label = re.search(r'<div id="question">(.*?)</div>', dialog, re.DOTALL).group(1)
    assert '<p class="leaving" hidden></p>' in label
    assert 'leavingLine.textContent = pending?.leaving' in (STATIC / "app.js").read_text(encoding="utf-8")


def test_the_words_of_what_waits_are_the_servers():
    """The question, its answers and the lines about it differ between a message and a file."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "messaggio in attesa" not in document and "Apri il messaggio" not in document
    assert "Invio questo messaggio" not in document and "Non inviare" not in document
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    for used in ("pending.yes", "pending.no", "pending.said", "pending.hold", "pending.heading"):
        assert used in script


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
        "La tua risposta non è stata accolta: la conversazione che vedevi era già finita. "
        "Qui sopra c'è quella aperta ora."
    )
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    decide = re.search(r"async function decide\(.*?\n}", script, re.DOTALL).group(0)
    assert 'drawRefusal("decide-closed")' in decide


def test_a_message_waiting_is_told_by_conversation_and_number():
    """The numbers start again from 1 with each server: alone they do not tell a new Pending call from an old one."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    body = re.search(r"function drawPending\(\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    assert "`${conversation} ${pending.number}`" in body
    assert "told = pending.number" not in body


def test_a_message_just_shown_cannot_be_answered_yet():
    """It may appear under the pointer of a double click on the one before: one yes approves only the call shown."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert int(re.search(r"const NOTICING = (\d+);", script).group(1)) >= 900  # the slowest double click
    assert "const canDecide = () => online && !sending && noticing === null;" in script
    pending = re.search(r"function drawPending\(\) \{(.*?)\n\}", script, re.DOTALL).group(1)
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
    """The second tap on what covered it, the menu, another view or the confirmation, falls where its answers now are."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    hold = re.search(r"function holdAnswers\(\) \{(.*?)\n\}", script, re.DOTALL).group(1)
    assert re.search(r"NOTICING\);\s+drawControls\(\);$", hold)  # disabled at once, not at the next update
    assert "onUncover: holdAnswers" in script
    shell = (STATIC / "shell.js").read_text(encoding="utf-8")
    menu = re.search(r"function setMenu\(open\) \{(.*?)\n\}", shell, re.DOTALL).group(1)
    assert "if (closing) onUncover();" in menu
    view = re.search(r"function show\(\) \{(.*?)\n\}", shell, re.DOTALL).group(1)
    assert 'if (name === "") onUncover();' in view
    closed = re.search(r'dialog\.addEventListener\("close", \(\) => \{(.*?)\n\}\);', script, re.DOTALL).group(1)
    assert "holdAnswers();" in closed


def test_the_download_of_the_question_is_a_link_never_held():
    """It leaves the question as it is: only the two answers are buttons, and only buttons are held."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    template = document.split('<template id="message">')[1].split("</template>")[0]
    assert '<a class="download" download>Scarica<span class="sr"> <span class="which"></span></span></a>' in template
    assert template.index('class="download"') < template.index('class="decide"')


def test_a_name_keeps_its_spaces_wherever_it_is_shown():
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    kept = re.search(r"([^{}]*)\{ white-space:pre-wrap; \}\s*/\* names \*/", style)
    assert kept and {s.strip() for s in kept.group(1).split("*/")[-1].split(",")} == {
        ".to dd", ".message .decide button", "#waiting .thing b", "dialog .leaving",
        ".steps-title", ".documents .title",  # a step of the Plan is a `.text`, kept by that rule
    }  # fmt: skip
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'link.querySelector(".which").textContent = file.name;' in script


def test_both_answers_look_disabled_while_they_are():
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    rule = re.search(r"\.decide button:disabled[^{]*\{(.*?)\}", style)
    assert rule and "color:var(--off-ink);" in rule.group(1)
    assert rule.start() > style.index(".decide button:hover")  # the pointer on it does not light it up


def test_the_drawer_closes_where_the_page_stops_showing_it():
    """A rotated phone or a widened window uncovers the message waiting, and closing the drawer holds its answers."""
    shell = (STATIC / "shell.js").read_text(encoding="utf-8")
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    [narrow] = re.findall(r"@media (\(max-width:\d+px\)) \{", style)
    assert f'const narrow = matchMedia("{narrow}");' in shell
    assert 'narrow.addEventListener("change", ' in shell


def test_every_colour_is_named_in_the_themes():
    style = (STATIC / "style.css").read_text(encoding="utf-8")
    rules = re.sub(r"^:root.*?\}", "", style, flags=re.DOTALL | re.MULTILINE)
    assert re.findall(r":[^;{]*(#[0-9a-fA-F]{3,8}\b|\brgb\(|\bhsl\()", rules) == []


def test_views_say_nothing_before_the_state_is_known(start):
    words = [attrs for _, attrs in start.tags if attrs.get("class") == "nothing"]
    assert len(words) == 8 and all("hidden" in attrs for attrs in words)


def test_every_id_of_the_page_is_there_once():
    ids = re.findall(r'\bid="([^"]+)"', (STATIC / "index.html").read_text(encoding="utf-8"))
    assert sorted(ids) == sorted(set(ids))


def test_a_page_of_the_web_is_a_link_that_opens_apart():
    page, script = ((STATIC / name).read_text(encoding="utf-8") for name in ("index.html", "app.js"))
    template = page.split('<template id="web-page">')[1].split("</template>")[0]
    assert '<a target="_blank" rel="noopener noreferrer"></a>' in template and "si apre in un'altra scheda" in template
    assert "link.href = url" in script and "...pages.map(drawPage)" in script and "scheda" not in script


def test_files_are_chosen_with_a_button_and_every_refusal_has_its_words(start):
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<button type="button" class="attach" id="attach"[^>]*>Allega</button>', document)
    assert re.search(r'<input type="file" id="files" multiple hidden accept="\.png,\.jpg,\.jpeg,\.webp,\.pdf"', document)
    for code, words in {
        "attachment_type": "Posso leggere solo immagini PNG, JPEG o WebP e PDF.",
        "attachment_size": "Il file supera i 20 MB.",
        "attachment_count": "Puoi allegare al massimo 4 file.",
    }.items():
        assert f'data-refusal="{code}" hidden>{words}</p>' in document
    for code in ("attachment_missing", "attachment_failed", "attachment_damaged", "attachment_alone"):
        assert f'data-refusal="{code}"' in document


def test_the_view_of_the_documents_says_what_is_sent():
    view = (STATIC / "index.html").read_text(encoding="utf-8").split('data-view="conoscenza"')[1].split("</section>")[0]
    assert "PDF" in view and "OpenAI" in view and "Le pagine con tabelle o immagini vengono mostrate al modello" in view


def test_the_view_of_the_files_says_where_they_are_and_how_to_delete_one():
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    view = document.split('data-view="file"')[1].split('data-view="esecuzioni"')[0]
    assert ('I tuoi file e quelli che IRIS crea per te, in <code id="folder"></code>. '
            "Per cancellare un file, toglilo dalla cartella o chiedilo a IRIS.") in view  # fmt: skip
    for words in (
        "<h2>I tuoi file</h2>",
        "Qui troverai i file della cartella: i tuoi e quelli che IRIS crea per te.",
        "Qui vedi i 200 più recenti: gli altri sono nella cartella.",
    ):
        assert words in view
    assert "<button" not in view and "<input" not in view  # read only


@pytest.mark.parametrize("name", ["file", "document"])
def test_a_file_is_a_download_named_to_a_screen_reader(name):
    """`download` has no value: the name is that of the server, and a file gone meanwhile does not leave the page."""
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    template = document.split(f'<template id="{name}">')[1].split("</template>")[0]
    assert '<a class="download" download>Scarica<span class="sr"> <span class="which"></span></span></a>' in template
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert '`/api/files/${path.split("/").map(encodeURIComponent).join("/")}`' in script


def test_the_documents_are_between_the_answer_and_its_sources():
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    exchange = document.split('<template id="exchange">')[1].split("</template>")[0]
    assert exchange.index('class="answer"') < exchange.index('<ul class="documents"') < exchange.index('class="sources"')
    assert "Non è più nella cartella" in document.split('<template id="document">')[1].split("</template>")[0]


def test_the_headings_of_a_table_are_a_line_of_their_own_under_the_words_quoted():
    page, script, style = ((STATIC / name).read_text(encoding="utf-8") for name in ("index.html", "app.js", "style.css"))
    template = page.split('<template id="source">')[1].split("</template>")[0]
    assert '<q></q><span class="columns"></span>' in template
    assert 'put(item, "columns", columns);' in script  # hidden when there are none
    rule = re.search(r"^\.sources \.columns \{(.*?)\}", style, re.MULTILINE).group(1)
    assert "display:block;" in rule and "color:var(--soft);" in rule


# the Modes


def source(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def test_the_settings_are_an_entry_and_a_view_once_the_modes_are_known():
    page, script = source("index.html"), source("app.js")
    assert re.search(r'<li id="settings-on" hidden><a class="entry" href="#impostazioni" data-entry="impostazioni">', page)
    assert re.search(r'<li id="settings-off"><span class="entry off"', page)
    assert 'byId("settings-on").hidden = settings === null;' in script
    assert 'byId("settings-off").hidden = settings !== null;' in script
    view = page.split('data-view="impostazioni"')[1].split("</section>\n    </section>")[0]
    assert 'tabindex="0" role="region" aria-label="Impostazioni"' in view
    for words in ("<h2>Modalità</h2>", "IRIS sta lavorando: puoi cambiare modalità quando ha finito.", "Tabelle nei PDF"):
        assert words in view


def test_a_card_has_its_words_and_a_button_named_by_the_mode():
    page, script = source("index.html"), source("app.js")
    card = page.split('<template id="mode-card">')[1].split("</template>")[0]
    assert 'tabindex="-1"' in card  # where the focus goes after a change
    for words in ('<span class="in-use">In uso</span>', "Sa fare anche", '<button type="button">Passa a <span class="name"></span></button>'):
        assert words in card
    assert '"/api/mode"' in script


def test_the_header_names_the_mode_and_leads_to_the_settings():
    page, style = source("index.html"), source("style.css")
    header = re.search(r'<header class="top">(.*?)</header>', page, re.DOTALL).group(1)
    assert '<a class="mode-chip" id="mode-chip" href="#impostazioni" hidden><span class="sr">Modalità </span><span class="name"></span></a>' in header
    chip = re.search(r"^\.mode-chip \{(.*?)\}", style, re.MULTILINE).group(1)
    assert "flex:none;" in chip and "text-overflow" not in chip  # never cut: the title gives way
    phone = style.split("@media (max-width:760px)")[1]
    assert "min-height:40px;" in re.search(r"\.mode-chip \{(.*?)\}", phone).group(1)
    assert "min-width:0;" in re.search(r"^\.top h1 \{(.*?)\}", style, re.MULTILINE).group(1)


def test_the_line_of_a_change_of_mode_stands_above_the_request():
    page, script = source("index.html"), source("app.js")
    exchange = page.split('<template id="exchange">')[1].split("</template>")[0]
    assert 'Da qui IRIS risponde in modalità <span class="name"></span>' in exchange
    assert exchange.index('class="mode-line"') < exchange.index('class="request"')
    assert "exchange.mode_changed" in script


def test_a_refused_change_of_mode_has_words_of_its_own_in_the_view():
    page = source("index.html")
    view = page.split('data-view="impostazioni"')[1].split("</main>")[0]
    for code, words in {
        "busy": "Modalità non cambiata: IRIS sta lavorando.",
        "closed": "Modalità non cambiata: la conversazione che vedevi è finita. Scegli di nuovo.",
        "unsaved": "Potrai cambiare modalità quando la conversazione sarà salvata.",
        "mode": "Non riesco a leggere quella modalità. Resta quella di prima.",
        "memory": "Non riesco a salvare la scelta. Resta la modalità di prima.",
        "silent": "Non so se la modalità è cambiata: guarda quale è in uso qui sotto.",
        "other": "Modalità non cambiata.",
    }.items():
        assert f'data-refusal="mode-{code}" hidden>{words}</p>' in view


def test_a_change_of_mode_is_told_and_keeps_the_focus_in_the_view():
    script = source("app.js")
    change = re.search(r"async function changeMode\(.*?\n}", script, re.DOTALL).group(0)
    assert "announce(" in change and ".focus(" in change and "updateNow();" in change
    draw = re.search(r"function drawSettings\(.*?\n}", script, re.DOTALL).group(0)
    assert "things.get(" in draw  # cards that did not change are not rebuilt


def test_the_plan_is_under_its_request_and_says_its_states_in_words():
    document = (STATIC / "index.html").read_text(encoding="utf-8")
    exchange = re.search(r'<template id="exchange">(.*?)</template>', document, re.DOTALL).group(1)
    assert exchange.index('class="request"') < exchange.index('<details class="plan"') < exchange.index('class="steps"')
    step = re.search(r'<template id="plan-step">(.*?)</template>', document, re.DOTALL).group(1)
    assert re.search(r'class="mark"[^>]*aria-hidden="true"', step)  # the sign alone says nothing
    assert 'class="said"' in step


def test_the_plan_is_folded_by_the_page_only_when_it_appears_or_its_request_ends():
    """Whatever else the person unfolds or folds stays so."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert re.findall(r".*plan\.open = .*", script) == [
        '  if (first || (ended && plan.dataset.ended === "no")) plan.open = !ended;'
    ]
