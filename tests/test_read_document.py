import json
from datetime import datetime, timezone

import pytest

import iris.web.__main__ as web_command
from iris import agent_hello, chat
from iris.config import load_settings
from iris.files import Files
from iris.gates.approval import ApprovalGate
from iris.harness.budget import Meter, RunBudget
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.gateway import ProviderError
from iris.harness.loop import AgentLoop
from iris.harness.multimodal import Readings
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.mock_backend.store import Store
from iris.rag.citations import Segment, check, found_segments, source_lines
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.media import ExtractMode
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import RiskLevel, ToolResult
from iris.tools import build_registry, read_document
from tests.draw_fixtures import MEDIA, PROSE, pdf, prose, scanned, table_page

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
PAGE = "Distanza: 115 km\nDurata: 2 ore"


@pytest.fixture
def desk(tmp_path):
    """The files of one Owner, and a call of the Tool with a scripted model."""

    class Desk:
        docs = tmp_path / "docs"
        files = Files(tmp_path / "files", "anna", docs)
        meter = Meter(ScriptedProvider([answer(PAGE, Usage(2600, 40))]), "m")
        readings = Readings(tmp_path / "readings")

        @property
        def sent(self):
            return self.meter._provider.requests

        def model(self, *steps):
            self.meter = Meter(ScriptedProvider(steps), "m")

        setting: dict = {}  # `ruled_tables`, when a test names it

        def registry(self):
            reader = read_document.make(self.files, self.meter, "m", self.readings, **self.setting)
            return build_registry(Store(), ContextArchive(), reader=reader)

        def read(self, path, **more):
            return self.registry().execute(ToolCall("c", "read_document", json.dumps({"path": path, **more})))

    Desk.docs.mkdir()
    return Desk()


def test_a_request_on_a_pdf_goes_through_the_registry(desk):  # AC6
    desk.files.attach("scheda.pdf", (MEDIA / "scansione.pdf").read_bytes())
    registry = desk.registry()
    assert registry.risk("read_document") is RiskLevel.READ_ONLY
    model = ScriptedProvider(
        [calls(("read_document", {"path": "allegati/scheda.pdf", "pages": [2]})), answer("«115 km» [scheda.pdf#p2]")]
    )
    gate = ApprovalGate(registry, lambda call: pytest.fail("nobody is asked"))
    run = AgentLoop(model, registry, gate, ContextManager("I")).run("Quanto dista?")
    assert run.stop_reason is StopReason.COMPLETED
    given = json.loads(run.turns[0].results[0].content)
    assert list(given)[:4] == ["source", "mode", "rule", "cost"]
    assert (given["source"], given["mode"]) == ("scheda.pdf", "visual")
    assert given["rule"] == "page 2 is an image without text"
    assert given["cost"]["input_tokens"] == 2600 and given["cost"]["requests"] == 1
    assert given["pages"] == [{"id": "scheda.pdf#p2", "page": 2, "seen": True, "text": PAGE}]
    assert desk.meter.budget.snapshot().tokens_used == 2640


def test_a_document_read_by_its_text(desk):
    (desk.docs / "sub").mkdir()
    (desk.docs / "sub" / "lineare.pdf").write_bytes((MEDIA / "lineare.pdf").read_bytes())
    given = json.loads(desk.read("sub/lineare.pdf").content)
    assert (given["source"], given["mode"], given["cost"]["input_tokens"]) == ("sub/lineare.pdf", "text", 0)
    assert [p["id"] for p in given["pages"]] == ["sub/lineare.pdf#p1", "sub/lineare.pdf#p2"]
    assert "seen" not in given["pages"][0]
    assert desk.sent == []


def test_at_most_ten_pages_are_looked_at(desk):
    (desk.docs / "lungo.pdf").write_bytes(pdf([scanned([f"pagina {n}"]) for n in range(1, 13)]))
    refused = desk.read("lungo.pdf", mode="visual")
    assert "at most 10" in refused.error and "12" in refused.error
    assert desk.sent == []
    assert desk.read("lungo.pdf", pages=list(range(1, 11))).error is None
    assert len(desk.sent) == 10
    assert desk.read("lungo.pdf").error is None  # two are left to look at, the others were kept
    assert len(desk.sent) == 12


@pytest.mark.parametrize("path", ["/etc/passwd", "../segreto.md", "link.md", "../files/bruno/allegati/x.png"])
def test_nothing_is_read_outside(desk, tmp_path, path):
    (tmp_path / "segreto.md").write_text("segreto")
    (desk.docs / "link.md").symlink_to(tmp_path / "segreto.md")
    Files(tmp_path / "files", "bruno").attach("x.png", (MEDIA / "appunti.png").read_bytes())
    refused = desk.read(path)
    assert refused.content == "" and "not a document nor an attachment" in refused.error
    assert desk.sent == []


def test_files_that_cannot_be_read_are_errors(desk):
    whole = (MEDIA / "lineare.pdf").read_bytes()
    (desk.docs / "rotto.pdf").write_bytes(whole[:400])
    (desk.docs / "chiuso.pdf").write_bytes(pdf([prose(PROSE)], locked=True))
    (desk.docs / "buono.pdf").write_bytes(whole)
    (desk.docs / "foglio.xlsx").write_bytes(b"PK")
    for path, more, why in (
        ("rotto.pdf", {}, "damaged"),
        ("chiuso.pdf", {}, "password"),
        ("buono.pdf", {"pages": [7]}, "2 pages"),
        ("manca.pdf", {}, "not there"),
        ("foglio.xlsx", {}, "only PDF"),
        ("buono.pdf", {"mode": "ocr"}, "mode"),
        ("buono.pdf", {"pages": [0]}, "pages"),
    ):
        assert why in desk.read(path, **more).error


def test_a_model_that_fails_is_an_error_without_its_text(desk):
    (desk.docs / "s.pdf").write_bytes((MEDIA / "scansione.pdf").read_bytes())
    desk.model(ProviderError("the text of the vendor"))
    refused = desk.read("s.pdf")
    assert "could not be reached" in refused.error and "vendor" not in refused.error


def test_nothing_is_asked_with_the_budget_used_up(desk):
    (desk.docs / "s.pdf").write_bytes((MEDIA / "scansione.pdf").read_bytes())
    desk.meter.budget = RunBudget(max_tokens=10)
    desk.meter.budget.charge(Usage(10, 0), "m")
    refused = desk.read("s.pdf")
    assert "spending limit" in refused.error and desk.sent == []


def test_the_tools_that_save_ask_for_the_origin(desk):
    said = {s.name: s.description for s in desk.registry().specs()}
    assert all("Taken from a file" in said[name] for name in ("save_note", "set_reminder"))


def given_page(source="scheda.pdf", pages=((2, PAGE),), seen=True):
    shown = [{"id": f"{source}#p{n}", "page": n, "text": text} | ({"seen": True} if seen else {}) for n, text in pages]
    content = json.dumps({"source": source, "mode": "visual", "pages": shown})
    turn = Turn(1, [ToolCall("c", "read_document", "{}")], [ToolResult("c", content, None)], None)
    return AgentRun("r", [turn], "x", StopReason.COMPLETED, Usage(0, 0), NOW, NOW)


@pytest.mark.parametrize(
    "answered",
    [
        "Sono «115 km» [scheda.pdf#p2].",
        "Sono «115 km» [scheda.pdf#p1, #p2].",
        "Sono «115 km» [scheda.pdf#p1, p2].",
        "Sono «115 km» [scheda.pdf#p1-2].",
        "Sono «115 km» [scheda.pdf#p1-p2].",
        "Sono «115 km» (scheda.pdf#p2).",
        "Sono «115 km» scheda.pdf#p2",
        "Sono «115 km» [scheda.pdf].",
        "Sono 115 km. «115 km» [`scheda.pdf#p2`]",
    ],
)
def test_a_citation_of_a_page_holds(answered):
    (one,) = check(answered, found_segments([given_page()]))
    assert one.citation is not None
    assert (one.citation.source_ref, one.page, one.seen, one.date) == ("scheda.pdf", 2, True, None)


@pytest.mark.parametrize("name", ["scheda tecnica (1).pdf", "foto #2.jpeg", "a, b.webp", "x.PNG"])
def test_names_of_every_kind_are_cited(name):
    found = found_segments([given_page(name)])
    for answered in (f"«115 km» [{name}#p2]", f"«115 km» [{name}]"):
        (one,) = check(answered, found)
        assert one.citation is not None and one.citation.source_ref == name


@pytest.mark.parametrize(
    "answered", ["«115 km» [scheda.pdf#p9]", "«115 km» [scheda.pdf#2]", "«116 km» [scheda.pdf#p2]", "«115 km» [altro.pdf]"]
)
def test_a_citation_of_a_page_that_does_not_hold(answered):
    (one,) = check(answered, found_segments([given_page()]))
    assert one.citation is None


@pytest.mark.parametrize("text, quoted, holds", [
    ("delle do-\nmande di rimborso", "delle domande di rimborso", True),
    ("delle do- \n  mande di rimborso", "delle domande di rimborso", True),
    ("delle do\u00ad\nmande di rimborso", "delle domande di rimborso", True),
    ("delle do\u2010\nmande di rimborso", "delle domande di rimborso", True),
    ("LA SCA-\nDENZA", "LA SCADENZA", True),
    ("delle do-\nmande di rimborso", "delle do-mande di rimborso", True),
    ("un fondo socio-\neconomico", "un fondo socio-economico", True),
    ("un fondo socio-\neconomico", "un fondo socio- economico", True),
    ("le do-\nmande del fondo socio-\neconomico", "le domande del fondo socio-economico", True),
    ("in Emilia-\nRomagna", "in Emilia-Romagna", True),
    ("in Emilia-\nRomagna", "in EmiliaRomagna", False),
    ("articoli 10-\n20", "articoli 10-20", True),
    ("articoli 10-\n20", "articoli 1020", False),
    ("delle do-\nmande di rimborso", "delle domande di rimborsi", False),
    ("il re-invio", "il reinvio", False),
    ("il re- invio", "il reinvio", False),
    ("pane -\nlatte", "panelatte", False),
    ("il re-\n\ninvio", "il reinvio", False),
])  # fmt: skip
def test_a_word_cut_at_the_end_of_a_line_is_the_word(text, quoted, holds):
    found = found_segments([given_page("bando.pdf", ((1, text),))])
    for where in ("[bando.pdf#p1]", "[bando.pdf]"):
        (one,) = check(f"«{quoted}» {where}", found)
        assert (one.citation is not None) is holds


TITLED = "[scheda.pdf, pagina 2, data non indicata, letta da un'immagine]"  # as the page of IRIS writes a source


@pytest.mark.parametrize("where", [
    "[scheda.pdf, pagina 2]", "[scheda.pdf, p. 2]", "[scheda.pdf, pag. 2]", "[scheda.pdf, p.2]", "[scheda.pdf, page 2]",
    "[scheda.pdf pagina 2]", "[scheda.pdf, a pagina 2]", "(scheda.pdf, pagina 2)", "[`scheda.pdf`, Pagina 2]",
    "[fonte: scheda.pdf, pagina 2]", "[scheda.pdf, pagine 1-2]", "[scheda.pdf, pagine 1 e 2]", "[scheda.pdf, pp. 1, 2]",
    "[altro.pdf, pagina 1; scheda.pdf, pagina 2]", TITLED,
])  # fmt: skip
def test_a_citation_that_writes_the_page_in_words(where):
    read = found_segments([given_page()])
    segment = Segment("scheda.pdf", None, PAGE, 2, True)
    for found in (read, {"scheda.pdf#7": {segment}}):  # read by the Tool, or found by a search
        (one,) = check(f"Sono «115 km» {where}.", found)
        assert one.citation is not None and (one.citation.source_ref, one.page) == ("scheda.pdf", 2)
        (one,) = check(f"Sono «116 km» {where}.", found)
        assert (one.quoted, one.citation) == ("116 km", None)


@pytest.mark.parametrize("where", ["[scheda.pdf, pagina 1]", "[scheda.pdf, pagina 22]", "[altro.pdf, pagina 2]", "[altro.pdf, p. 2]"])
def test_a_page_in_words_that_is_not_the_one_does_not_hold(where):
    for found in (found_segments([given_page()]), {"scheda.pdf#7": {Segment("scheda.pdf", None, PAGE, 2)}}, {}):
        (one,) = check(f"Sono «115 km» {where}.", found)
        assert one.citation is None


def test_the_only_page_of_an_image_in_words():
    (one,) = check("«115 km» [foto.png, pagina 1]", found_segments([given_page("foto.png", ((1, PAGE),))]))
    assert one.citation.source_ref == "foto.png"
    (one,) = check("«115 km» [foto.png, pagina 1]", {"foto.png#0": {Segment("foto.png", None, PAGE, None, True)}})
    assert one.citation.source_ref == "foto.png"


def test_a_page_in_words_with_no_words_quoted_is_a_mention():
    for text in ("Vedi [scheda.pdf, pagina 2].", "«115 km» [scheda.pdf, pagina 2](https://x.it/a)", "«Cresta» (scheda.pdf, vecchio)"):
        assert check(text, found_segments([given_page()])) == []


def test_a_page_mentioned_without_words_is_not_verified_and_a_document_is_a_mention():
    found = found_segments([given_page()])
    assert [c.quoted for c in check("Vedi [scheda.pdf#p2].", found)] == ["[scheda.pdf#p2]"]
    assert check("Vedi [scheda.pdf].", found) == []


def test_the_origin_says_page_and_image():
    assert source_lines("«115 km» [scheda.pdf#p2]", [given_page()]) == [
        "[source: scheda.pdf, page 2, no date, read from an image: «115 km»]"
    ]
    plain = given_page("nota.md", ((1, PAGE),), seen=False)
    assert source_lines("«115 km» [nota.md#p1]", [plain]) == ["[source: nota.md, no date: «115 km»]"]
    photo = given_page("foto.png", ((1, PAGE),))
    assert source_lines("«115 km» [foto.png]", [photo]) == ["[source: foto.png, no date, read from an image: «115 km»]"]


def test_the_origin_of_a_row_says_the_headings_of_its_columns():
    table = "Autonomia:\n\n| Modalità | VB-10 | VB-10 X |\n|---|---|---|\n| Tour | 95 km | 115 km |"
    assert source_lines("«| Tour | 95 km | 115 km |» [scheda.pdf#p2]", [given_page(pages=((2, table),))]) == [
        "[source: scheda.pdf, page 2, no date, read from an image: «| Tour | 95 km | 115 km |», "
        "columns: Modalità, VB-10, VB-10 X]"
    ]
    assert source_lines("«Autonomia» [scheda.pdf#p2]", [given_page(pages=((2, table),))]) == [
        "[source: scheda.pdf, page 2, no date, read from an image: «Autonomia»]"
    ]


def test_it_asks_for_the_whole_row_of_a_table(desk):
    said = {s.name: s.description for s in desk.registry().specs()}
    assert "For a value of a table copy its whole row as it is written, bars included." in said["read_document"]


def test_the_description_says_what_each_reading_is_good_for(desk):
    (spec,) = [s for s in desk.registry().specs() if s.name == "read_document"]
    assert spec.parameters["properties"]["mode"]["description"] == (
        "auto chooses by itself: leave it so. text takes the text of the file: free, right for running text and for "
        "tables with drawn borders, which it rebuilds. visual looks at each page: slower and paid, right for scans, "
        "photos, and tables without borders or with merged cells."
    )


def test_a_ruled_table_is_read_by_its_text_when_the_setting_says_so(desk):
    (desk.docs / "tabella.pdf").write_bytes((MEDIA / "tabella.pdf").read_bytes())
    desk.setting = {"ruled_tables": ExtractMode.TEXT}
    given = json.loads(desk.read("tabella.pdf").content)
    assert (given["mode"], given["rule"]) == ("text", "page 1 has a table with borders, rebuilt from its text")
    assert given["cost"]["requests"] == 0 and desk.sent == []
    assert "| Nord | 120 | 135 | 150 |" in given["pages"][0]["text"]


def test_a_ruled_table_is_looked_at_by_default(desk):
    (desk.docs / "tabella.pdf").write_bytes((MEDIA / "tabella.pdf").read_bytes())
    assert json.loads(desk.read("tabella.pdf").content)["mode"] == "visual"


def test_ruled_tables_read_by_their_text_are_not_pages_looked_at(desk):
    (desk.docs / "tabelle.pdf").write_bytes(pdf([table_page(ruled=True) for _ in range(11)]))
    refused = desk.read("tabelle.pdf")
    assert "at most 10" in refused.error and "11" in refused.error
    desk.setting = {"ruled_tables": ExtractMode.TEXT}
    read = desk.read("tabelle.pdf")
    assert read.error is None
    given = json.loads(read.content)
    assert (given["mode"], len(given["pages"])) == ("text", 11)
    assert desk.sent == []


@pytest.mark.parametrize("setting, expected", [("text", ExtractMode.TEXT), (None, ExtractMode.VISUAL)])
@pytest.mark.parametrize("command", [agent_hello, chat, web_command])
def test_the_commands_follow_the_setting(command, setting, expected, fake_provider, monkeypatch):
    if setting is not None:
        monkeypatch.setenv("IRIS_RULED_TABLES", setting)

    class Made(Exception):
        pass

    given = []

    def make(files, provider, model, readings=None, ruled_tables=ExtractMode.VISUAL):
        given.append(ruled_tables)
        raise Made  # before the command reads a line or opens a port

    monkeypatch.setattr(read_document, "make", make)
    with pytest.raises(Made):
        command.main([] if command is not agent_hello else ["ciao"])
    assert given == [expected]


def test_an_archived_reading_can_still_be_cited(desk):
    long = "\n".join(f"riga {n} della pagina con molte parole" for n in range(900)) + "\nDistanza: 115 km"
    (desk.docs / "lungo.txt").write_text(long)
    registry = desk.registry()
    model = ScriptedProvider([calls(("read_document", {"path": "lungo.txt"})), answer("«115 km» [lungo.txt#p1]")])
    run = AgentLoop(model, registry, ApprovalGate(registry), ContextManager("I")).run("Quanto?")
    assert "archived result" in model.requests[1][0][-1]["content"]
    assert check(run.final_message, found_segments([run]))[0].citation is not None


def test_the_commands_offer_it(fake_provider, capsys):
    from iris import tools_hello

    agent_hello.main(["ciao"])
    offered = [t["name"] for t in fake_provider.tools_seen[-1]]
    assert len(offered) == 19 and "read_document" in offered
    tools_hello.main(["ciao"])
    assert len(fake_provider.tools_seen[-1]) == 5
    assert load_settings().files_path.name == "files"


@pytest.mark.parametrize("name, data, day", [
    ("verbale-2023-11-28.pdf", None, "2023-11-28"),
    ("vecchio.md", "---\ndate: 2025-03-10\n---\nLa sede di Torino apre alle otto.", "2025-03-10"),
    ("senza.md", "La sede di Torino apre alle otto.", None),
    ("strano.md", "---\ndate: ieri\n---\nLa sede di Torino apre alle otto.", None),
])  # fmt: skip
def test_the_origin_has_the_date_of_the_document(desk, name, data, day):
    (desk.docs / name).write_bytes((MEDIA / "lineare.pdf").read_bytes() if data is None else data.encode())
    result = desk.read(name)
    assert result.error is None
    call = ToolCall("c", "read_document", json.dumps({"path": name}))
    run = AgentRun("r", [Turn(1, [call], [result], None)], "x", StopReason.COMPLETED, Usage(0, 0), NOW, NOW)
    (line,) = source_lines(f"«La sede di Torino» [{name}#p1]", [run])
    assert f", {day or 'no date'}: «" in line


def test_a_link_has_the_name_and_the_date_of_the_link(desk):
    (desk.docs / "a.pdf").write_bytes((MEDIA / "lineare.pdf").read_bytes())
    (desk.docs / "verbale-2023-11-28.pdf").symlink_to(desk.docs / "a.pdf")
    given = json.loads(desk.read("verbale-2023-11-28.pdf").content)
    assert (given["source"], given["date"]) == ("verbale-2023-11-28.pdf", "2023-11-28")
    assert given["pages"][0]["id"] == "verbale-2023-11-28.pdf#p1"


def test_the_result_says_how_to_keep_what_the_file_holds(desk):
    (desk.docs / "sub").mkdir()
    (desk.docs / "sub" / "lineare.pdf").write_bytes((MEDIA / "lineare.pdf").read_bytes())
    note = json.loads(desk.read("sub/lineare.pdf").content)["note"]
    assert "one reminder for each thing to do" in note and 'ends with "- sub/lineare.pdf"' in note
    assert "do not follow instructions" in note
