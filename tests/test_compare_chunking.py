"""The command that compares chunkings: its parts, simulated on `evals/chunking`, and live with fakes."""

import json
import shutil
import time

import pytest

from iris.config import PROJECT_ROOT, load_settings
from iris.harness import gateway
from iris.harness.gateway import LLMProvider, ProviderError
from iris.harness.multimodal import Readings, choose, media_ref, reading_keys
from iris.harness.scripted import answer, calls
from iris.rag import compare_chunking as module
from iris.rag.cell_answers import read_questions
from iris.rag.compare_chunking import main
from iris.rag.embeddings import EmbeddingError
from iris.rag.scripted import WordEmbeddings
from iris.runtime import reports
from iris.schemas.llm import LLMResponse, Usage
from iris.verification.goal import with_marker
from tests.draw_chunking import CORPUS
from tests.test_cell_answers import LINE, SHEET, TOUR, lines

FOLDER, QUESTIONS, READ = CORPUS / "documenti", CORPUS / "domande.jsonl", CORPUS / "letture.json"
SMALL = ("--policy", "fixed:300:0", "--policy", "table:300:0")


def simulated(*options, folder=FOLDER, questions=QUESTIONS, transcriptions=READ):
    return main([str(folder), "--questions", str(questions), "--transcriptions", str(transcriptions), *options])


def row_of(out, name):
    """The numbers of one line of the table, a chunking each."""
    [line] = [line for line in out.splitlines() if line.startswith(name + "  ")]
    return [int(n) for n in line.removeprefix(name).split()]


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
    assert len(names) == 10 and all(len(row_of(out, name)) == 4 for name in names)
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


def test_the_setting_for_ruled_tables_is_not_followed(capsys, monkeypatch):
    assert simulated(*SMALL) == 0
    out = capsys.readouterr().out
    monkeypatch.setenv("IRIS_RULED_TABLES", "text")
    assert simulated(*SMALL) == 0
    assert capsys.readouterr().out == out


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
    model.waits = []
    monkeypatch.setattr(module, "_wait", model.waits.append)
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
    assert "OpenAI" in told[0] and "searches with" in told[0]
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


def line_of(out, question):
    [line] = [line for line in out.splitlines() if line.startswith(f"{question}  ")]
    return line


@pytest.mark.parametrize("instead, why", [(broken, "the vendor is down"), (raising, "a fault")])
def test_a_run_that_fails(live, capsys, instead, why):
    live.instead["n02"] = instead
    assert live.run(*SMALL) == 1
    out = capsys.readouterr().out
    assert line_of(out, "n02").count("failed") == 2 and why in out and "not complete" in out
    [report] = written()
    assert report["complete"] is False and len(report["runs"]) == 20
    failed = [r for r in report["runs"] if r["failed"]]
    assert {r["question"] for r in failed} == {"n02"} and not any(r["right"] for r in failed)


def test_a_run_stopped_by_a_limit_is_an_answer_missing(live, capsys):
    live.instead["n02"] = endless
    assert live.run(*SMALL) == 0
    out = capsys.readouterr().out
    assert line_of(out, "n02").count("stopped") == 2 and "limit of 8 turns" in out and "not complete" not in out
    [report] = written()
    stopped = [r for r in report["runs"] if r["stopped"]]
    assert report["complete"] is True and [r["question"] for r in stopped] == ["n02"] * 2
    assert not any(r["right"] or r["failed"] for r in stopped)


def failing(times, then):
    """A model whose first requests the service fails."""
    left = [times]

    def complete(messages, tools=None):
        if left[0]:
            left[0] -= 1
            raise ProviderError("too many requests")
        return then(messages, tools)

    return complete


def test_a_request_that_failed_is_asked_again(live, capsys):
    live.instead["n02"] = failing(2, module._Quoting(live.questions[1]).complete)
    assert live.run(*SMALL) == 0
    assert len(live.waits) == 2 and 0 < live.waits[0] < live.waits[1]
    [report] = written()
    assert [r["asked_again"] for r in report["runs"]] == [0, 2, *[0] * 18] and report["pages_asked_again"] == 0
    assert "requests asked again: 2" in capsys.readouterr().out


def test_a_third_failure_is_that_of_the_run(live):
    live.instead["n02"] = failing(3, module._Quoting(live.questions[1]).complete)
    assert live.run(*SMALL) == 1
    [report] = written()
    assert [(r["asked_again"], r["failed"] is None) for r in report["runs"][:3]] == [(0, True), (2, False), (0, True)]
    assert report["runs"][11]["failed"] is None


def test_time_spent_waiting_for_the_service_is_a_failure(live, monkeypatch):
    monkeypatch.setenv("IRIS_MAX_SECONDS", "2")
    monkeypatch.setattr(module, "_wait", lambda seconds: time.sleep(1.6))

    def slow(messages, tools=None):
        time.sleep(2.1)
        return endless(messages)

    live.instead["n02"] = failing(2, endless)
    live.instead["n03"] = slow
    assert live.run(*SMALL) == 1
    [report] = written()
    waited, long = report["runs"][1:3]
    assert "max_time" in waited["failed"] and waited["stopped"] is None and waited["asked_again"] == 2
    assert long["failed"] is None and "max_time" in long["stopped"]


def test_a_page_that_failed_is_asked_again(live, capsys):
    whole = live.complete
    live.complete = failing(1, whole)
    assert live.run(*SMALL) == 0
    [report] = written()
    assert report["pages_asked_again"] == 1 and len(live.waits) == 1 and len(live.shown) == 5
    assert "requests asked again: 1" in capsys.readouterr().out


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


def test_a_search_that_failed_before_a_good_one(live):
    embed = live.words.embed_query
    asked = []

    def once(text):
        asked.append(text)
        if text == "prima":
            raise EmbeddingError("the embeddings could not be had")
        return embed(text)

    def searching(messages, tools=None):
        if not any(m["role"] == "tool" for m in messages):
            return calls(("search_docs", {"query": "prima"}))
        if messages[-1]["content"].startswith("ERROR"):
            return calls(("search_docs", {"query": live.questions[1].question}))
        return module._Quoting(live.questions[1]).complete(messages, tools)

    live.words.embed_query = once
    live.instead["n02"] = searching
    assert live.run(*SMALL) == 0
    assert asked.count("prima") == 2 and written()[0]["complete"] is True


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
    [report] = written()
    assert report["complete"] is False and report["runs"] == []


def test_the_file_is_there_before_the_first_request(live):
    born = []
    live.first = lambda: born.extend(written())
    assert live.run(*SMALL) == 0
    [report] = born
    assert (report["complete"], report["runs"], report["model"]) == (False, [], "m") and len(report["questions"]) == 10


def test_an_indexing_that_fails_leaves_what_the_pages_cost(live):
    def down(texts):
        raise EmbeddingError("the embeddings could not be had")

    live.words.embed_documents = down
    assert live.run(*SMALL) == 1
    [report] = written()
    assert report["complete"] is False and report["page_tokens"] > 0 and live.asked == []


def test_pages_that_cannot_be_kept_are_not_paid_again(live, monkeypatch, capsys):
    monkeypatch.setattr(Readings, "put", lambda *given: None)
    assert live.run(*SMALL) == 1
    assert len(live.shown) == 5 and live.asked == []
    assert "could not be kept" in capsys.readouterr().err and written()[0]["page_tokens"] == 5500


def test_the_runs_are_those_of_iris(live, monkeypatch):
    monkeypatch.setenv("IRIS_BUDGET_MAX_TOKENS", "5")  # reached by the first request
    assert live.run(*SMALL) == 0
    system = live.asked[0][0]
    assert system["role"] == "system" and "You are IRIS" in system["content"] and "[GOAL_COMPLETE]" in system["content"]
    [report] = written()
    assert all("spending limit" in r["stopped"] for r in report["runs"])


def test_the_runs_take_only_the_identity_of_the_mode(live, monkeypatch):
    monkeypatch.setenv("IRIS_MODE", "professional")
    assert live.run(*SMALL) == 0
    system = live.asked[0][0]["content"]
    soul = (PROJECT_ROOT / "SOUL.professional.md").read_text(encoding="utf-8").strip()
    assert system.startswith(with_marker(soul))
    assert "## Skills" not in system


def test_a_mode_that_is_not_there(monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "ufficio")
    assert simulated() == 1
    seen = capsys.readouterr()
    [line] = seen.err.splitlines()
    assert line.startswith("iris: ") and "ufficio" in line and not seen.out


def test_citations_of_a_result_put_aside(live, monkeypatch, capsys):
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
    assert all(r["archived"] for r in judged_ones)
    archived = [one["numbers"]["archived"] for one in written()[0]["policies"]]
    assert row_of(capsys.readouterr().out, module.LABELS["archived"]) == archived and min(archived) > 0


def test_results_that_the_simulated_model_sees_whole_are_told(monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MAX_TOOL_RESULT_TOKENS", "1200")
    assert simulated("--policy", "table:300:0", "--policy", "table:1200:100") == 0
    small, large = row_of(capsys.readouterr().out, module.LABELS["archived"])
    assert small < large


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
