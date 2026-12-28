"""The command that compares chunkings: its parts, simulated on `evals/chunking`, and live with fakes."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from iris.config import load_settings
from iris.harness import gateway
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.multimodal import Readings, choose, media_ref, reading_keys
from iris.harness.scripted import answer, calls
from iris.rag import compare_chunking as module
from iris.rag.compare_chunking import CompareError, Question, judged, main, read_questions, right
from iris.rag.embeddings import EmbeddingError
from iris.rag.scripted import WordEmbeddings
from iris.rag.support import CellRef
from iris.runtime import reports
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult
from tests.draw_chunking import CORPUS

FOLDER, QUESTIONS, READ = CORPUS / "documenti", CORPUS / "domande.jsonl", CORPUS / "letture.json"
SMALL = ("--policy", "fixed:300:0", "--policy", "table:300:0")
LINE = {
    "id": "q01",
    "question": "Quanta autonomia ha la VB-10 X in modalità Tour?",
    "answer": "115 km",
    "cell": {"source_ref": "scheda.pdf", "row": "Tour", "column": "VB-10 X", "value": "115 km"},
    "accept": [["115 km"], ["115.000 metri"]],
}
TOUR = Question("q01", LINE["question"], CellRef("scheda.pdf", "Tour", "VB-10 X", "115 km"), (("115 km",), ("115.000 metri",)))
SHEET = "| Modalità | VB-10 | VB-10 X |\n|---|---|---|\n| Eco | 130 km | 160 km |\n| Tour | 95 km | 115 km |"


def lines(*items):
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"


def simulated(*options, folder=FOLDER, questions=QUESTIONS, transcriptions=READ):
    return main([str(folder), "--questions", str(questions), "--transcriptions", str(transcriptions), *options])


def row_of(out, name):
    """The numbers of one line of the table, a chunking each."""
    [line] = [line for line in out.splitlines() if line.startswith(name + "  ")]
    return [int(n) for n in line.removeprefix(name).split()]


# Questions


def test_our_questions_are_read():
    found = read_questions(QUESTIONS)
    assert [q.id for q in found] == [f"n{n:02d}" for n in range(1, 13)]
    assert found[1].cell == CellRef("listino-noleggio.pdf", "Generatore 3 kW", "Peso", "42 kg")
    assert found[1].accept == (("42 kg",), ("42 chili",), ("42 chilogrammi",))
    priced = [q for q in found if q.cell.value.endswith(" €")]
    assert len(priced) == 6 and all(right(f"Sono € {q.cell.value[:-2]},00.", q.accept) for q in priced)


def test_questions_in_the_shape_of_the_course(tmp_path):
    (tmp_path / "q.jsonl").write_text(lines(LINE), encoding="utf-8")
    assert read_questions(tmp_path / "q.jsonl") == [TOUR]


@pytest.mark.parametrize(
    "third, told",
    [
        (json.dumps({k: v for k, v in LINE.items() if k != "cell"}), "cell"),
        ("{", "JSON"),
        (json.dumps(LINE | {"id": "q03", "accept": [[]]}), "accept"),
        (json.dumps(LINE | {"id": "q03", "accept": []}), "accept"),
        (json.dumps(LINE), "q01"),
    ],
)
def test_a_line_that_is_not_a_question(tmp_path, third, told):
    (tmp_path / "q.jsonl").write_text(lines(LINE, LINE | {"id": "q02"}) + third + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="line 3") as error:
        read_questions(tmp_path / "q.jsonl")
    assert told in str(error.value)


def test_a_file_without_questions(tmp_path):
    (tmp_path / "q.jsonl").write_text("\n")
    for path in (tmp_path / "q.jsonl", tmp_path / "none.jsonl"):
        with pytest.raises(CompareError, match=path.name):
            read_questions(path)


# The value given in an answer


@pytest.mark.parametrize("said, expected", [("Il martello.", False), ("Martello e incudine.", True), ("La pinza", True)])
def test_alternatives(said, expected):
    assert right(said, (("martello", "incudine"), ("pinza",))) is expected


@pytest.mark.parametrize(
    "said, expected",
    [
        ("L'autonomia è di 115 km.", True),
        ("L'autonomia è di «115 km» [scheda.pdf#0]", True),
        ("Sono 95 km: «| Tour | 95 km | 115 km |» [scheda.pdf#0]", False),
        ("Sono 95 km: “| Tour | 95 km | 115 km |” [scheda.pdf#0]", False),
        ('Sono 95 km: "| Tour | 95 km | 115 km |" [scheda.pdf#0]', False),
        ("Sono 95 km: «| Tour «X» | 95 km | 115 km |» [scheda.pdf#0]", False),
        (f"Sono 95 km: «{SHEET}» [scheda.pdf#0]", False),
        ("«| Tour | 95 km | 115 km |» [scheda.pdf#0]", False),
        ("Sono 115 km: «| Tour | 95 km | 115 km |» [scheda.pdf#0]\n\n[GOAL_COMPLETE]", True),
        ("Sono 1.115 km.", False),
        ("", False),
    ],
)
def test_a_row_quoted_is_not_the_value_given(said, expected):
    assert right(said, TOUR.accept) is expected


@pytest.mark.parametrize(
    "said, wanted, expected",
    [
        ("Sono 150€.", "150 €", True),
        ("Sono **150**€.", "150 €", True),
        ("Sono 150\u00a0€.", "150€", True),
        ("Pesa 42kg", "42 kg", True),
        ("Pesa 42 kg", "42kg", True),
        ("Costa €150", "€ 150", True),
        ("È larga 76cm", "76 cm", True),
        ("Il 64 % di tutto", "64%", True),
        ("Sono 1.150€", "150 €", False),
        ("Sono 150,50€", "150 €", False),
        ("Assorbe 150 kWh", "150 kW", False),
        ("Assorbe 150kWh", "150 kW", False),
        ("Nel 1987 e poi", "1987", True),
    ],
)
def test_the_space_before_a_unit_does_not_count(said, wanted, expected):
    assert right(said, ((wanted,),)) is expected


# What an answer counts


def run_that(said, stop=StopReason.COMPLETED, **more):
    segments = [
        {"id": "scheda.pdf#0", "source": "scheda.pdf", "date": "data non indicata", "text": SHEET},
        {"id": "altra.pdf#0", "source": "altra.pdf", "date": "data non indicata", "text": SHEET},
    ]
    now = datetime.now(timezone.utc)
    turn = Turn(1, [ToolCall("1", "search_docs", "{}")], [ToolResult("1", json.dumps({"segments": segments}), None)], None)
    return AgentRun("r", [turn], said, stop, Usage(0, 0), now, now, **more)


def counted(said, **more):
    one = judged(TOUR, run_that(said, **more))
    return one.right, one.supporting, one.not_supporting, one.unverified


def test_right_value_with_the_wrong_proof():  # AC13
    said = "Sono 115 km: «| Eco | 130 km | 160 km |» [scheda.pdf#0]"
    assert counted(said) == (True, 0, 1, 0)
    assert not judged(TOUR, run_that(said)).right_and_supported


def test_each_citation_is_counted_once_in_its_place():
    row = "«| Tour | 95 km | 115 km |»"
    said = f"115 km: {row} [scheda.pdf#0], «115 km» [scheda.pdf#0], {row} [altra.pdf#0], «| Tour | 9 km |» [scheda.pdf#0]. [GOAL_COMPLETE]"
    assert counted(said) == (True, 1, 1, 2)
    assert judged(TOUR, run_that(said)).right_and_supported


def test_a_wrong_value_with_the_right_proof():
    said = "Sono 95 km: «| Tour | 95 km | 115 km |» [scheda.pdf#0]"
    assert counted(said) == (False, 1, 0, 0) and not judged(TOUR, run_that(said)).right_and_supported


def test_an_answer_without_citations():
    assert counted("115 km.") == (True, 0, 0, 0)


def test_a_run_that_stopped_counts_nothing():
    said = "I stopped. 115 km «| Tour | 95 km | 115 km |» [scheda.pdf#0]"
    assert counted(said, stop=StopReason.ERROR, stop_detail="down") == (False, 0, 0, 0)
    assert "down" in judged(TOUR, run_that(said, stop=StopReason.ERROR, stop_detail="down")).failed


# Options


@pytest.mark.parametrize(
    "options, told",
    [
        (["--policy", "table:300"], "table:300"),
        (["--policy", "other:300:0"], "strategy"),
        (["--policy", "table:300:300"], "overlap"),
        (["--policy", "table:x:0"], "table:x:0"),
        (["--policy", "table:300:0"], "two"),
        (["--policy", "table:300:0", "--policy", "table:300:0"], "two"),
    ],
)
def test_a_chunking_that_is_not_valid(capsys, options, told):
    good = [] if told == "two" else ["--policy", "table:300:0"]
    assert main(["no-such-folder", "--questions", "no-such-file", *options, *good]) == 1
    seen = capsys.readouterr()
    assert seen.err.startswith("iris: --policy") and told in seen.err and "no-such" not in seen.err and not seen.out


def test_transcriptions_are_not_for_a_live_comparison(capsys):
    assert simulated("--live") == 1
    assert "--transcriptions" in capsys.readouterr().err


# Simulated


def test_the_four_chunkings_without_a_key(capsys):  # AC12
    person = load_settings(env_file=None)
    assert simulated() == 0
    out = capsys.readouterr().out
    assert "simulated" in out and "decides nothing" in out
    for policy in ("fixed 800/100", "recursive 800/100", "table 800/100", "table 1200/100"):
        assert policy in out
    names = [*module.LABELS.values()]
    assert len(names) == 9 and all(len(row_of(out, name)) == 4 for name in names)
    assert all(sum(line.startswith(f"n{n:02d}  ") for line in out.splitlines()) == 1 for n in range(1, 13))
    for path in (person.db_path, person.index_path, person.readings_path):
        assert not path.exists()
    assert list(reports.REPORTS.iterdir()) == []


def test_what_the_person_has_is_not_touched(capsys):
    person = load_settings(env_file=None)
    person.db_path.write_bytes(b"db")
    for folder in (person.index_path, person.readings_path):
        folder.mkdir()
        (folder / "kept.json").write_text("{}")
    everything = [person.db_path.parent, person.index_path.parent, person.readings_path.parent]
    before = [sorted((p, p.read_bytes()) for p in folder.rglob("*") if p.is_file()) for folder in everything]
    assert simulated(*SMALL) == 0
    assert before == [sorted((p, p.read_bytes()) for p in folder.rglob("*") if p.is_file()) for folder in everything]


def test_the_chunking_that_keeps_the_headings_wins(capsys):
    assert simulated(*SMALL) == 0
    out = capsys.readouterr().out
    for number in ("whole", "found", "right_and_supported"):
        fixed, table = row_of(out, module.LABELS[number])
        assert fixed < table, number


def test_only_the_tools_that_do_not_go_round_the_passages(monkeypatch):
    offered = []

    class Seeing(module._Quoting):
        def complete(self, messages, tools=None):
            offered.append({tool["name"] for tool in tools})
            return super().complete(messages, tools)

    monkeypatch.setattr(module, "_Quoting", Seeing)
    assert simulated(*SMALL) == 0
    assert len(offered) == 2 * 2 * 12  # two requests a Run
    for names in offered:
        assert "search_docs" in names and "recall" in names
        assert not names & {"read_document", "search_web", "crea_documento"}


def test_a_page_not_transcribed(tmp_path, capsys):
    read = json.loads(READ.read_text(encoding="utf-8"))
    read["listino-noleggio.pdf"]["testo"] = read["listino-noleggio.pdf"]["testo"].split("[pagina 3]")[0]
    (tmp_path / "read.json").write_text(json.dumps(read), encoding="utf-8")
    assert simulated(transcriptions=tmp_path / "read.json") == 1
    seen = capsys.readouterr()
    assert "listino-noleggio.pdf" in seen.err and "page 3" in seen.err and not seen.out


def test_transcriptions_of_another_shape(tmp_path, capsys):
    for text in ("[", "[]", '{"a.pdf": "x"}', '{"a.pdf": {"testo": 3}}'):
        (tmp_path / "read.json").write_text(text)
        assert simulated(transcriptions=tmp_path / "read.json") == 1
        assert "read.json" in capsys.readouterr().err


@pytest.fixture
def corpus(tmp_path):
    shutil.copytree(FOLDER, tmp_path / "docs")
    return tmp_path / "docs"


def test_a_document_that_fails(corpus, monkeypatch, capsys):
    (corpus / "vuoto.md").write_text("   ")
    monkeypatch.setattr(module, "_run", lambda *a, **k: pytest.fail("a question was asked"))
    assert simulated(folder=corpus) == 1
    seen = capsys.readouterr()
    assert "vuoto.md" in seen.err and "no text" in seen.err


def test_a_document_that_fails_for_one_chunking_only(monkeypatch, capsys):
    ingest = module.ingest

    def failing(paths, **given):
        report = ingest(paths, **given)
        if given["policy"].strategy == "table":
            report.errors[paths[0]] = "broken"
        return report

    monkeypatch.setattr(module, "ingest", failing)
    monkeypatch.setattr(module, "_run", lambda *a, **k: pytest.fail("a question was asked"))
    assert simulated(*SMALL) == 1
    assert "consegne-e-ritiri.pdf" in capsys.readouterr().err


def test_folders_that_cannot_be_compared(tmp_path, capsys):
    assert simulated(folder=tmp_path / "none") == 1
    assert simulated(folder=tmp_path) == 1
    assert capsys.readouterr().err.count("iris: ") == 2


def test_a_question_on_a_document_that_is_not_there(corpus, capsys):
    (corpus / "consegne-e-ritiri.pdf").unlink()
    assert simulated(folder=corpus) == 1
    assert "n08" in (err := capsys.readouterr().err) and "consegne-e-ritiri.pdf" in err


def test_a_cell_lost_by_the_search(tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "scheda.md").write_text(SHEET.replace("Tour", "Giro"))
    cell = LINE["cell"] | {"source_ref": "scheda.md", "row": "Giro"}
    found = LINE | {"cell": cell, "question": "Quanti km fa la VB-10 X?"}
    lost = LINE | {"id": "q02", "cell": cell, "question": "Dove si compra il pane?"}
    (tmp_path / "q.jsonl").write_text(lines(found, lost), encoding="utf-8")
    assert main([str(tmp_path / "docs"), "--questions", str(tmp_path / "q.jsonl")]) == 0
    out = capsys.readouterr().out
    assert row_of(out, module.LABELS["whole"]) == [2] * 4 and row_of(out, module.LABELS["found"]) == [1] * 4
    assert row_of(out, module.LABELS["right_and_supported"]) == [1] * 4


# Live, with fakes


class Model(LLMProvider):
    """Transcribes the pages in order, then answers as the simulated model but where `instead` says."""

    def __init__(self, questions):
        self.pages = [page for name in sorted(module._transcriptions(READ)) for page in module._transcriptions(READ)[name].values()]
        self.questions = questions
        self.instead = {}  # by id of the question
        self.shown = []  # pages
        self.asked = []  # messages of the Runs
        self.first = None  # called before the first request

    def complete(self, messages, tools=None):
        if self.first is not None:
            self.first, first = None, self.first
            first()
        content = messages[1]["content"]
        if isinstance(content, list):
            self.shown.append(content)
            return answer(self.pages[len(self.shown) - 1], Usage(1000, 100))
        self.asked.append(messages)
        [question] = [q for q in self.questions if q.question in content]
        given = self.instead.get(question.id, module._Quoting(question).complete)
        return given(messages, tools)


@pytest.fixture
def ten(tmp_path):
    (tmp_path / "ten.jsonl").write_text("\n".join(QUESTIONS.read_text(encoding="utf-8").split("\n")[:10]), encoding="utf-8")
    return tmp_path / "ten.jsonl"


@pytest.fixture
def live(monkeypatch, registry_snapshot, ten):
    model = Model(read_questions(ten))
    model.words = WordEmbeddings()
    gateway.register_provider("fake", lambda settings: model)
    monkeypatch.setenv("IRIS_PROVIDER", "fake"), monkeypatch.setenv("IRIS_MODEL", "m")
    monkeypatch.setenv("IRIS_RETRIEVAL_MIN_SCORE", "0.1")
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: model.words)
    model.run = lambda *options: main([str(FOLDER), "--questions", str(ten), "--live", *options])
    return model


def written():
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((reports.REPORTS / "chunking").glob("*-live.json"))]


def test_what_leaves_is_told_before(live, capsys):
    told = []

    def first():
        assert live.words.asked == []
        told.append(capsys.readouterr().out)

    live.first = first
    assert live.run() == 0
    assert "5 pages" in told[0] and "40 Runs" in told[0] and "3 documents" in told[0] and "10 questions" in told[0]
    assert "OpenAI" in told[0]
    out = capsys.readouterr().out
    assert len(live.shown) == 5 and "simulated" not in out
    [report] = written()
    assert report["complete"] is True and len(report["runs"]) == 40
    assert (report["model"], report["page_tokens"]) == ("m", 5500)
    [path] = (reports.REPORTS / "chunking").iterdir()
    assert str(path) in out
    assert reports.latest(reports.REPORTS) == []


def test_the_file_holds_what_was_printed(live, capsys):
    assert live.run(*SMALL) == 0
    out = capsys.readouterr().out
    [report] = written()
    for at, one in enumerate(report["policies"]):
        assert {name: row_of(out, label)[at] for name, label in module.LABELS.items()} == one["numbers"]
        runs = [r for r in report["runs"] if r["policy"] == one["policy"]]
        assert sum(r["tokens"] for r in runs) == one["numbers"]["tokens"] > 0
        usages = [r["run"]["usage"] for r in runs]
        assert sum(u["input_tokens"] + u["output_tokens"] for u in usages) == one["numbers"]["tokens"]
    assert [one["policy"] for one in report["policies"]] == [
        {"strategy": "fixed", "size": 300, "overlap": 0}, {"strategy": "table", "size": 300, "overlap": 0},
    ]  # fmt: skip
    assert [q["id"] for q in report["questions"]] == [q.id for q in live.questions]


def test_a_page_is_paid_once(live):
    assert live.run(*SMALL) == 0 and live.run(*SMALL) == 0
    assert len(live.shown) == 5 and len(written()) == 2


def test_without_credentials(monkeypatch, ten, capsys):
    assert main([str(FOLDER), "--questions", str(ten), "--live"]) == 1
    seen = capsys.readouterr()
    assert "OPENAI_API_KEY" in seen.err and "Traceback" not in seen.err and not seen.out
    assert not (reports.REPORTS / "chunking").exists()


def broken(messages, tools=None):
    raise ProviderError("the vendor is down")


def endless(messages, tools=None):
    return calls(("search_docs", {"query": "ancora"}))


def raising(messages, tools=None):
    raise RuntimeError("a fault")


@pytest.mark.parametrize("instead, why", [(broken, "the vendor is down"), (endless, "limit of 8 turns"), (raising, "a fault")])
def test_a_run_that_does_not_end(live, capsys, instead, why):
    live.instead["n02"] = instead
    assert live.run(*SMALL) == 1
    out = capsys.readouterr().out
    [line] = [line for line in out.splitlines() if line.startswith("n02  ")]
    assert line.count("failed") == 2 and why in out and "not complete" in out
    [report] = written()
    assert report["complete"] is False and len(report["runs"]) == 20
    failed = [r for r in report["runs"] if r["failed"]]
    assert {r["question"] for r in failed} == {"n02"} and not any(r["right"] for r in failed)


def test_a_search_that_the_embeddings_failed(live, capsys):
    embed = live.words.embed_query
    wanted = next(q.question for q in live.questions if q.id == "n03")
    asked = []

    def failing(text):
        asked.append(text)
        if text == wanted and asked.count(text) == 2:  # the search of the Run, not that of the program
            raise EmbeddingError("the embeddings could not be had")
        return embed(text)

    live.words.embed_query = failing
    assert live.run(*SMALL) == 1
    [report] = written()
    [failed] = [r for r in report["runs"] if r["failed"]]
    assert failed["question"] == "n03" and "embeddings" in failed["failed"] and not report["complete"]


def test_interrupted(live, capsys):
    def stop(messages, tools=None):
        raise KeyboardInterrupt

    live.instead["n03"] = stop
    assert live.run(*SMALL) == 1
    seen = capsys.readouterr()
    assert "interrupted" in seen.err and "not complete" in seen.out
    [report] = written()
    assert report["complete"] is False and [r["question"] for r in report["runs"]] == ["n01", "n02"]


def test_interrupted_while_the_pages_are_read(live, capsys):
    def stop():
        raise KeyboardInterrupt

    live.first = stop
    assert live.run(*SMALL) == 1
    assert "interrupted" in capsys.readouterr().err


def test_the_runs_are_those_of_iris(live, monkeypatch):
    monkeypatch.setenv("IRIS_BUDGET_MAX_TOKENS", "5")  # reached by the first request
    assert live.run(*SMALL) == 1
    system = live.asked[0][0]
    assert system["role"] == "system" and "You are IRIS" in system["content"] and "[GOAL_COMPLETE]" in system["content"]
    [report] = written()
    assert all("spending limit" in r["failed"] for r in report["runs"])


def test_citations_of_a_result_put_aside(live, monkeypatch):
    monkeypatch.setenv("IRIS_MAX_TOOL_RESULT_TOKENS", "500")
    row = "| Generatore 3 kW | EN-01 | 28 € | 100 € | 200 € | 42 kg |"
    seen = []

    def quoting(messages, tools=None):
        given = [m["content"] for m in messages if m["role"] == "tool"]
        if not given:
            return calls(("search_docs", {"query": f"Generatore 3 kW {row}"}))
        seen.extend(given)
        return answer(f"42 kg «{row}» [listino-noleggio.pdf]")

    live.instead["n02"] = quoting
    live.run("--policy", "table:800:100", "--policy", "table:1200:100")
    assert len(seen) == 2 and all(text.startswith("[archived result") for text in seen)
    judged_ones = [r for r in written()[0]["runs"] if r["question"] == "n02"]
    assert [(r["right"], r["supporting"], r["unverified"]) for r in judged_ones] == [(True, 1, 0)] * 2


# The key of a page


def test_reading_keys(tmp_path):
    readings, ref = Readings(tmp_path / "readings"), media_ref(FOLDER / "listino-noleggio.pdf")
    keys = reading_keys(ref, "m")
    assert list(keys) == [1, 2, 3] and len(set(keys.values())) == 3
    readings.put(keys[2], "x", "m", Usage(0, 0))
    assert choose(ref, readings=readings, model="m").to_send == (1, 3)
    assert choose(ref, readings=readings, model="other").to_send == (1, 2, 3)


def test_the_simulated_model_knows_only_what_was_found():
    asked = module._Quoting(TOUR)
    [call] = asked.complete([{"role": "user", "content": "x"}], []).tool_calls
    assert json.loads(call.arguments) == {"query": TOUR.question}

    def said(text) -> LLMResponse:
        segments = [{"id": "a.pdf#0", "text": "Tour e basta"}, {"id": "a.pdf#1", "text": text}]
        return asked.complete([{"role": "tool", "content": json.dumps({"segments": segments})}], []).content

    assert said(SHEET) == "115 km «| Tour | 95 km | 115 km |» [a.pdf#1]"
    assert "115" not in said(SHEET.replace("115", "116")) and "115" not in said("Tour\n115 km")
