"""The Tool on the documents, the Citations the program checks, and the commands that offer them."""

import json
from datetime import date, datetime, timezone

import pytest

from iris import agent_hello, chat
from iris.config import load_settings
from iris.harness.gateway import register_provider
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.rag import documents as documents_module
from iris.rag.citations import check, found_segments, source_lines
from iris.rag.documents import Documents
from iris.rag.index import DocumentIndex, EmbeddingMismatch
from iris.rag.ingest import ingest
from iris.rag.scripted import WordEmbeddings
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import RiskLevel, ToolResult
from iris.tools import build_registry
from iris.mock_backend.store import Store

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
OLD = "Lavoro agile: due giorni a settimana."
NEW = "Lavoro agile: **tre giorni** a\nsettimana, dal 1 aprile."


@pytest.fixture
def words(monkeypatch):
    words = WordEmbeddings()
    monkeypatch.setattr(documents_module, "embeddings_from_config", lambda settings: words)
    monkeypatch.setenv("IRIS_EMBEDDING_MODEL", "words")
    return words


@pytest.fixture
def index(tmp_path, words):
    """Put these documents in the index of the settings: name -> (text, date)."""

    def put(**given):
        folder, paths = tmp_path / "docs", []
        folder.mkdir(exist_ok=True)
        for name, (text, day) in given.items():
            path = folder / f"{name}.md"
            path.write_text(f"---\ndate: {day}\n---\n{text}" if day else text)
            paths.append(str(path))
        into = DocumentIndex(load_settings().index_path, "words")
        assert not ingest(paths, index=into, embeddings=words, root=folder).errors

    return put


@pytest.fixture
def versions(index):
    index(a2023=(OLD, "2023-02-01"), a2025=(NEW, "2025-03-10"), note=("Lavoro agile in riunione.", None))


def search(**arguments):
    registry = build_registry(Store(), retriever=Documents(load_settings()).now().retriever)
    return registry.execute(ToolCall("1", "search_docs", json.dumps(arguments)))


def run_with(*contents, final="", name="search_docs"):
    turns = [Turn(i, [ToolCall("c", name, "{}")], [ToolResult("c", c, None)], None) for i, c in enumerate(contents, 1)]
    return AgentRun("r", turns, final, StopReason.COMPLETED, Usage(0, 0), NOW, NOW)


def test_origin_and_date_come_before_the_text(versions):
    given = json.loads(search(query="lavoro agile").content)
    assert [list(s) for s in given["segments"]] == [["id", "source", "date", "text"]] * 3
    assert {s["id"]: s["date"] for s in given["segments"]} == {
        "a2023.md#0": "2023-02-01", "a2025.md#0": "2025-03-10", "note.md#0": "data non indicata"}  # fmt: skip
    assert "latest date" in given["note"]


def test_one_date_says_nothing_of_versions(index):
    index(a=("Lavoro agile.", "2025-01-01"), b=("Lavoro agile.", None))
    assert "latest" not in json.loads(search(query="lavoro agile").content)["note"]


def test_after(versions):
    given = json.loads(search(query="lavoro agile", after="2024-01-01").content)
    assert [s["id"] for s in given["segments"]] == ["a2025.md#0"]


@pytest.mark.parametrize("after", ["ieri", "20250310", "2025-02-30", "2025-W11-1"])
def test_after_not_a_date(versions, after):
    assert search(query="x", after=after).error == "after: must be a date like 2025-03-10"


def test_nothing_found_tells_the_model_to_say_so(versions):
    given = json.loads(search(query="paella valenciana").content)
    assert given["segments"] == [] and "do not tell it" in given["note"]


def test_the_tool_is_read_only_and_does_not_let_choose_the_index(versions):
    registry = build_registry(Store(), retriever=Documents(load_settings()).now().retriever)
    [spec] = [s for s in registry.specs() if s.name == "search_docs"]
    assert spec.risk is RiskLevel.READ_ONLY and set(spec.parameters["properties"]) == {"query", "k", "after"}
    assert "search_docs" not in {s.name for s in build_registry(Store()).specs()}


def test_embeddings_that_fail_are_an_outcome(versions, words):
    registry = build_registry(Store(), retriever=Documents(load_settings()).now().retriever)
    words.fails = True
    result = registry.execute(ToolCall("1", "search_docs", '{"query": "x"}'))
    assert result.content == "" and "embeddings could not be had" in result.error


# Citations


def checked(answer_text, versions=None, *more):
    return check(answer_text, found_segments([run_with(search(query="lavoro agile").content), *more]))


@pytest.mark.parametrize("quoted", ["tre giorni a settimana", "Lavoro agile: tre giorni", "tre  giorni\na settimana", "**tre giorni**", "tre gior\u00adni"])
def test_a_citation_that_holds_gives_the_origin(versions, quoted):
    [one] = checked(f"Sono tre: «{quoted}» [a2025.md#0].")
    assert (one.citation.chunk_id, one.citation.source_ref, one.date) == ("a2025.md#0", "a2025.md", date(2025, 3, 10))


@pytest.mark.parametrize(
    "text",
    [
        "«quattro giorni» [a2025.md#0]",
        "«tre giorni» [a2023.md#0]",  # words of another Segment
        "«tre giorni» [altro.md#0]",
        "«re giorni a» [a2025.md#0]",  # part of a word
        "«...» [a2025.md#0]",
        "Sono tre [a2025.md#0].",  # no words to look for
    ],
)
def test_a_citation_that_does_not_hold(versions, text):
    [one] = checked(text)
    assert one.citation is None and one.date is None


@pytest.mark.parametrize(
    "written",
    [
        "«Cresta» [1] costa. Poi «tre giorni» [a2025.md#0]",
        "Dice «lavoro» [sic] e poi «tre giorni» [a2025.md#0]",
        "«tre giorni». [a2025.md#0]",
        "«tre giorni» ([a2025.md#0])",
        "«tre giorni» **[a2025.md#0]**",
        "“tre giorni” [a2025.md#0]",
        'Il "Cresta" e "tre giorni" [a2025.md#0]',
        "«tre giorni» [a2023.md#0, a2025.md#0]",
        "«tre giorni» [a2025.md#0][a2023.md#0]",
        "«tre giorni» [`a2025.md#0`]",
        "«tre giorni» `[a2025.md#0]`",
        "«tre giorni» [a2023.md#0-1, a2025.md#0]",
        "«tre giorni» [a2025.md#4, 0]",
        "«tre giorni» (a2025.md#0)",
        "«tre giorni» a2025.md#0.",
        "«tre giorni», `a2025.md#0`",
        "«tre giorni» 【a2025.md#0】",
        "«tre giorni» — a2025.md#0",
        "«tre giorni» – [a2025.md#0]",
        "«tre giorni» [a2025.md#0], vedi https://x.it/altro.md#3 e altro.md",
    ],
)
def test_other_ways_to_write_a_citation_that_holds(versions, written):
    [one] = checked(written)
    assert (one.quoted, one.citation.chunk_id) == ("tre giorni", "a2025.md#0")


@pytest.mark.parametrize("text,quoted", [
    ("Sono _tre giorni_ in tutto", "tre giorni"), ("usa nome_file qui", "usa nome_file"),
    ("perche\u0301 costa", "perché costa"), ("costa 6 euro", "6"),
])  # fmt: skip
def test_marks_and_accents_do_not_count(text, quoted):
    content = json.dumps({"segments": [{"id": "a [b], c.md#0", "source": "a [b], c.md", "date": "data non indicata", "text": text}]})
    assert check(f"«{quoted}» [a [b], c.md#0]", found_segments([run_with(content)]))[0].citation
    assert check("«file» [a [b], c.md#0]", found_segments([run_with(content)]))[0].citation is None


@pytest.mark.parametrize("quoted,text", [
    ("500 euro", "costa 1.500 euro"), ("costa 1", "costa 1.500 euro"), ("costa 1", "costa 1,5 euro"), ("5%", "sale del 3,5%"),
    ("5 gradi", "fanno -5 gradi"), ("5 gradi", "fanno \u22125 gradi"), ("510 euro", "sono 5*10 euro"),
])  # fmt: skip
def test_part_of_a_number_is_not_a_quotation(quoted, text):
    content = json.dumps({"segments": [{"id": "a.md#0", "source": "a.md", "date": "data non indicata", "text": text}]})
    found = found_segments([run_with(content)])
    assert check(f"«{quoted}» [a.md#0]", found)[0].citation is None
    assert check(f"«{text}» [a.md#0]", found)[0].citation


@pytest.mark.parametrize("where", ["[`a.md#1`]", "[a.md#1, 2]", "[a.md#1-2]", "(a.md#1)", "([a.md#1])", "[vedi a.md#1]", "[a.md#1 e a.md#2]", "a.md#1", "`a.md#1`", "**a.md#1**",
                                   "【a.md#1】", "— a.md#1", "hr/a.md#1-2", "A.TXT#1"])  # fmt: skip
@pytest.mark.parametrize("words", ["«inventato» ", ""])
def test_a_made_up_citation_is_shown_however_it_is_written(where, words):
    [one] = check(f"Costa dieci {words}{where}.", {})
    assert one.citation is None


@pytest.mark.parametrize("where", ["a2025.md#0", "`a2025.md#0`", "【a2025.md#0】", "— a2025.md#0", "secondo a2025.md#0", "a2025.md#7"])
def test_words_that_are_not_there_are_shown_without_brackets_too(versions, where):
    [one] = checked(f"Sono «quattro giorni» {where}.")
    assert one.citation is None


@pytest.mark.parametrize("between", ["secondo", "come si legge nel documento", "(orario estivo), cfr.", "è scritto in", "— fonte:"])
def test_words_and_an_identifier_in_the_same_sentence_are_one_citation(versions, between):
    held, made_up = checked(f"«tre giorni» [a2025.md#0]. «quattro giorni» {between} a2025.md#0.")
    assert held.citation and (made_up.quoted, made_up.citation) == ("quattro giorni", None)
    [one] = checked(f"Sono «tre giorni» {between} a2025.md#0.")
    assert (one.quoted, one.citation.chunk_id) == ("tre giorni", "a2025.md#0")


@pytest.mark.parametrize("text", [
    "«Cresta» costa. Come dice a2025.md#0, sono «tre giorni» [a2025.md#0]",
    "«Cresta»: bella!\nCome dice a2025.md#0, sono «tre giorni» [a2025.md#0]",
    "Sono «tre giorni» [a2025.md#0]. La «Cresta» è su https://x.it/a.md#3",
])  # fmt: skip
def test_words_of_another_sentence_are_not_of_the_identifier(versions, text):
    held = [c for c in checked(text) if c.citation]
    assert [(c.quoted, c.citation.chunk_id) for c in held] == [("tre giorni", "a2025.md#0")]
    assert "Cresta" not in [c.quoted for c in checked(text)]


@pytest.mark.parametrize("made_up", [
    "a2025.md#0: «quattro giorni»", "Secondo a2025.md#0 «quattro giorni»", "«quattro giorni». Vedi a2025.md#0",
    "'quattro giorni' a2025.md#0", "Sono quattro, a2025.md#0", "«quattro giorni» come detto\na2025.md#0", "«quattro giorni» [1] a2025.md#0",
])  # fmt: skip
def test_a_good_citation_hides_nothing(versions, made_up):
    [shown] = checked(made_up)
    held, still = checked(f"«tre giorni» [a2025.md#0]. {made_up}")
    assert held.citation and still == shown and still.citation is None


def test_a_document_of_another_folder_is_not_the_one_cited(versions):
    held, other = checked("«tre giorni» [a2025.md#0], come in hr/a2025.md#0")
    assert held.citation and (other.quoted, other.citation) == ("hr/a2025.md#0", None)


def test_a_name_with_spaces_without_brackets():
    content = json.dumps({"segments": [{"id": f"note di riunione.md#{n}", "source": "note di riunione.md", "date": "data non indicata", "text": t}
                                       for n, t in ((1, "tre giorni"), (12, "due giorni"))]})  # fmt: skip
    found = found_segments([run_with(content)])
    for text, name in (("«tre giorni» note di riunione.md#1", "note di riunione.md#1"), ("«due giorni» note di riunione.md#12.", "note di riunione.md#12")):
        [one] = check(text, found)
        assert one.citation.chunk_id == name
    [one] = check("«quattro giorni» note di riunione.md#1", found)
    assert (one.quoted, one.citation) == ("quattro giorni", None)


def given(source, **texts):
    """What a search found of one document: its passages by number, as `_10="..."`."""
    segments = [{"id": f"{source}#{n[1:]}", "source": source, "date": "data non indicata", "text": t} for n, t in texts.items()]
    return found_segments([run_with(json.dumps({"segments": segments}))])


@pytest.mark.parametrize("where", [
    "[a2025.md]", "(a2025.md)", "【a2025.md】", "[`a2025.md`]", "([a2025.md])", "**[a2025.md]**", ". [a2025.md]",
    "[fonte: a2025.md]", "[vedi a2025.md]", "[cfr. a2025.md]", "[source: a2025.md]", "[a2023.md, a2025.md]",
    "[a2023.md e a2025.md]", "[a2023.md#0, a2025.md]", "[a2025.md](a2025.md)", "[altro.md][a2025.md]",
])  # fmt: skip
def test_a_citation_that_names_only_the_document(versions, where):
    [one] = checked(f"Sono «tre giorni» {where}.")
    assert (one.quoted, one.citation.chunk_id, one.date) == ("tre giorni", "a2025.md#0", date(2025, 3, 10))
    assert one.citation.source_ref == "a2025.md"


@pytest.mark.parametrize("made_up", [
    "«quattro giorni» [a2025.md]", "«tre giorni» [a2023.md]", "«tre giorni» [altro.md]", "«tre giorni» [hr/a2025.md]",
    "«tre giorni» (note di casa.txt)", "«tre giorni» [orari e turni.md]", "«tre giorni» [Orari, estate.md]", "«tre giorni» [ALTRO.MD]",
])  # fmt: skip
def test_a_made_up_citation_of_a_document_is_shown(versions, made_up):
    [one] = checked(made_up)
    assert one.citation is None and one.date is None
    held, still = checked(f"«tre giorni» [a2025.md#0]. Poi {made_up}")
    assert held.citation and still == one


@pytest.mark.parametrize("text", [
    "Vedi [a2025.md].", "Il file (a2025.md) lo dice.", "«tre giorni» [a2025.md](https://x.it/a2025.md)", "«Cresta» [1]",
    "«Cresta» [nota]", "«Cresta» (il file a2025.md è vecchio)", "«tre giorni» secondo a2025.md", "«Cresta» (https://x.it/a.md)",
])  # fmt: skip
def test_a_document_mentioned_is_not_a_citation(versions, text):
    assert checked(text) == []


@pytest.mark.parametrize("text", [
    'Il testo dice "le ferie sono {}" (versione vigente).', 'Tubo da 2" (acciaio): {}; da 3" (rame).',
    'Il testo dice "le ferie sono {}" [1].',
])  # fmt: skip
def test_a_citation_inside_a_longer_quotation(versions, text):
    for where in ("[a2025.md#0]", "[a2025.md]"):
        [one] = checked(text.format(f"«tre giorni» {where}"))
        assert (one.quoted, one.citation.chunk_id) == ("tre giorni", "a2025.md#0")
        [one] = checked(text.format(f"«quattro giorni» {where}"))
        assert (one.quoted, one.citation) == ("quattro giorni", None)


@pytest.mark.parametrize("where", ["[a2025.md#0]", "[a2025.md]"])
@pytest.mark.parametrize("outer", ["(come in b.md)", "[b.md#1]"])
def test_two_citations_one_inside_the_other_are_both_shown(versions, where, outer):
    whole, inner = checked(f'Il testo dice "le ferie sono «tre giorni» {where}" {outer}.')
    assert whole.citation is None and (inner.quoted, inner.citation.chunk_id) == ("tre giorni", "a2025.md#0")


@pytest.mark.parametrize("inner", ['"Orari" (orari.md)', "«Turni» [turni.md#2]"])
@pytest.mark.parametrize("where", ["[a.md#0]", "[a.md]"])
def test_a_citation_that_is_text_of_the_document_is_not_of_the_answer(inner, where):
    found = given("a.md", _0=f"Per i turni vedi {inner} e chiedi.")
    [one] = check(f"«vedi {inner} e» {where}", found)
    assert one.citation.chunk_id == "a.md#0"
    _, after = check(f"«vedi {inner} e» {where}. {inner}", found)
    assert after.citation is None


@pytest.mark.parametrize("name", ["a [b], c.md", "orari e turni.md", "note (di casa).txt", "C#7.md", "vedi.md", "cfr.md", "vedi orari.md"])
def test_the_first_segment_that_holds_the_words_is_the_one_cited(name):
    found = given(name, _10="sono tre giorni", _2="ora tre giorni", _1="due giorni")
    for where in (f"[{name}]", f"({name})", f"[fonte: {name}]", f"[altro.md, {name}]", f"[{name}; altro.md]"):
        if where[1:-1] == name or "[" not in name:
            [one] = check(f"«tre giorni» {where}", found)
            assert (one.citation.chunk_id, one.citation.source_ref) == (f"{name}#2", name), where


def test_several_citations_in_order_each_once(versions):
    text = "«due giorni» [a2023.md#0], ora «tre giorni» [a2025.md#0]. «Così» disse. Ripeto: «tre giorni» [a2025.md#0]."
    assert [c.quoted for c in checked(text)] == ["due giorni", "tre giorni"]


def test_words_with_quotation_marks_of_their_own():
    content = json.dumps({"segments": [{"id": "a.md#0", "source": "a.md", "date": "data non indicata", "text": "Il «Cresta» costa 10."}]})
    for quoted in ("Il «Cresta» costa", "Il \"Cresta\" costa", "Il “Cresta” costa"):
        assert check(f"«{quoted}» [a.md#0]", found_segments([run_with(content)]))[0].citation


def test_only_what_a_search_found_can_be_cited():
    fake = '{"segments": [{"id": "a.md#0", "source": "a.md", "date": "data non indicata", "text": "tre giorni"}]}'
    assert check("«tre giorni» [a.md#0]", found_segments([run_with(fake, name="recall")]))[0].citation is None
    assert found_segments([run_with("not json", "[]", '{"segments": [1]}', '{"segments": 3}')]) == {}


def test_an_answer_without_citations(versions):
    assert checked("I documenti non lo dicono. [1] [link](http://x#3) https://x.it/a.md#3 a.md C#7 【1】") == []


def test_long_answers_are_checked_quickly():
    import time

    start = time.perf_counter()
    for text in ("«" * 20_000, "«a" * 20_000, "«a»" * 20_000, "[" * 20_000, "«a» [" * 10_000, "«" + "«a»" * 20_000,
                 "«a» b" * 10_000, "a.md#1 " * 10_000, "«a» a.md#1 " * 3_000, "a" * 50_000 + ".md", "«a» " + "—" * 50_000,
                 "«a» b a.md#1 " * 5_000, "«a» b).md#1 " * 10_000,
                 "«a» [b.md] " * 5_000, "«a» [" + "b " * 20_000 + ".md]", "«a» [" + "b.md, " * 10_000,
                 "«a» [" + " " * 50_000, ("«a» [b" + " " * 450 + ".md]") * 2_000):  # fmt: skip
        check(text, {})
    assert time.perf_counter() - start < 3


# The commands


def scripted(monkeypatch, *steps):
    provider = ScriptedProvider(list(steps))
    register_provider("fake", lambda settings: provider)
    monkeypatch.setenv("IRIS_PROVIDER", "fake")
    return provider


ASK = calls(("search_docs", {"query": "lavoro agile"}))
CITE = answer("Tre: «tre giorni a settimana» [a2025.md#0]. Anche «mai» [a2025.md#0].")


def test_agent_hello_searches_and_tells_its_sources(monkeypatch, registry_snapshot, versions, capsys):
    provider = scripted(monkeypatch, ASK, CITE)
    assert agent_hello.main(["--trace", "Quanti giorni?"]) == 0
    seen = capsys.readouterr()
    assert "[source: a2025.md, 2025-03-10: «tre giorni a settimana»]" in seen.err
    assert "[citation not verified: mai]" in seen.err and "[source" not in seen.out
    assert '"name": "search_docs"' in seen.err
    assert "search_docs" in {t["name"] for t in provider.requests[0][1]}


def test_chat_cites_what_was_found_earlier(monkeypatch, registry_snapshot, versions, capsys):
    import io

    scripted(monkeypatch, ASK, answer("Tre."), CITE)
    monkeypatch.setattr("sys.stdin", io.StringIO("Quanti giorni?\nSicura?\n"))
    assert chat.main([]) == 0
    assert "[source: a2025.md, 2025-03-10" in capsys.readouterr().err


def test_nothing_indexed_changes_no_request(monkeypatch, registry_snapshot, words, capsys):
    provider = scripted(monkeypatch, answer("Ciao"))
    assert agent_hello.main(["Ciao"]) == 0
    assert "search_docs" not in {t["name"] for t in provider.requests[0][1]}
    assert "documents" not in capsys.readouterr().err and words.asked == []


@pytest.mark.parametrize("name,why", [("IRIS_EMBEDDING_MODEL", "index them again"), (None, "OPENAI_API_KEY is not set")])
def test_an_index_that_cannot_be_searched_is_told_and_the_rest_works(monkeypatch, registry_snapshot, versions, capsys, name, why):
    from iris.rag.embeddings import embeddings_from_config

    monkeypatch.setattr(documents_module, "embeddings_from_config", embeddings_from_config)
    if name:
        monkeypatch.setenv(name, "other")
    provider = scripted(monkeypatch, answer("Ciao"))
    assert agent_hello.main(["Ciao"]) == 0
    err = capsys.readouterr().err
    assert "the documents are not searched" in err and why in err
    assert "search_docs" not in {t["name"] for t in provider.requests[0][1]}


def test_documents_follow_the_index(index, words):
    documents = Documents(load_settings())
    assert documents.now().retriever is None
    index(a=("Gatto", None))
    first = documents.now()
    assert [d.source_ref for d in first.documents] == ["a.md"] and documents.now() is first
    index(b=("Cane", "2025-01-01"))
    assert [d.source_ref for d in documents.now().documents] == ["a.md", "b.md"]


def test_documents_indexed_again_with_another_model(tmp_path, versions):
    documents = Documents(load_settings())
    retriever = documents.now().retriever
    other = DocumentIndex(load_settings().index_path, "other", anew=True)
    ingest([str(tmp_path / "docs" / "note.md")], index=other, embeddings=WordEmbeddings(), root=tmp_path / "docs")
    other.commit()
    assert isinstance(documents.now().problem, EmbeddingMismatch)
    registry = build_registry(Store(), retriever=retriever)
    assert "index them again" in registry.execute(ToolCall("1", "search_docs", '{"query": "x"}')).error


def test_it_asks_for_the_whole_row_of_a_table(versions):
    registry = build_registry(Store(), retriever=Documents(load_settings()).now().retriever)
    said = {s.name: s.description for s in registry.specs()}
    assert "For a value of a table copy its whole row as it is written, bars included." in said["search_docs"]


def test_source_lines_without_a_date():
    content = '{"segments": [{"id": "a.md#0", "source": "a.md", "date": "data non indicata", "text": "tre"}]}'
    assert source_lines("«tre» [a.md#0]", [run_with(content)]) == ["[source: a.md, no date: «tre»]"]
