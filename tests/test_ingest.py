"""Documents become Segments: cutting, headers, the index on disk and the command."""

import time
from datetime import date

import pytest

from iris.config import ConfigError, load_settings
from iris.providers.openai_embeddings import OpenAIEmbeddings
from iris.rag import ingest as module
from iris.rag.citations import Segment, check
from iris.rag.index import DocumentIndex, EmbeddingMismatch, IndexUnusable
from iris.rag.ingest import chunk, ingest, main
from iris.rag.retriever import Retriever
from iris.schemas.knowledge import ChunkPolicy, IngestReport
from iris.rag.scripted import WordEmbeddings

LONG = "\n\n".join(f"Paragrafo {i}. " + "Una frase qualunque del testo. " * 8 for i in range(12))
PROSE = LONG + "\n\n" + "Una riga sola, senza paragrafi. " * 40
HEAD = "| Modalità | VB-10 | VB-10 X |\n|---|---|---|"


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


@pytest.fixture
def index(tmp_path):
    return DocumentIndex(tmp_path / "index", "words")


def write(folder, name, text, day=None):
    path = folder / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"---\ntitle: X\ndate: {day}\n---\n\n{text}" if day else text, encoding="utf-8")
    return str(path)


def run(index, docs, *paths, embeddings=None, **more):
    return ingest(list(paths), index=index, embeddings=embeddings or WordEmbeddings(), root=docs, **more)


@pytest.mark.parametrize("strategy", ["recursive", "fixed"])
@pytest.mark.parametrize("size,overlap", [(200, 0), (200, 50), (800, 100), (7, 6), (1, 0)])
def test_segments_are_passages_of_the_text_and_lose_nothing(strategy, size, overlap):
    marks = ["", " ", "", ". ", "", "\n", "", "\n\n"]
    text = "".join(chr(0x4E00 + i) + marks[i % 8] for i in range(3000))  # no character twice: each place is certain
    chunks = chunk(text, ChunkPolicy(size, overlap, strategy))
    assert all(0 < len(c.content) <= size for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    covered = 0
    for c in chunks:
        at = text.index(c.content, 0 if overlap else covered)
        assert not text[covered:at].strip()
        covered = at + len(c.content)
    assert not text[covered:].strip()


def test_a_cut_falls_between_paragraphs_when_it_can():
    chunks = chunk(LONG, ChunkPolicy(600, 0))
    assert all(c.content.startswith("Paragrafo") for c in chunks)


def test_overlap_repeats_the_end_of_the_segment_before():
    first, second, *_ = chunk("parola " * 100, ChunkPolicy(100, 30))
    assert first.content[-20:] in second.content[:35] and second.content.startswith("parola")


def cut(text, size, overlap=0):
    return [c.content for c in chunk(text, ChunkPolicy(size, overlap, "table"))]


def test_a_long_table_is_cut_between_rows():
    rows = [f"| riga {n:02} | {n * 10} km | {n * 12} km |" for n in range(40)]
    found = cut("\n".join([HEAD, *rows]), 400, 100)
    assert len(found) > 3 and all(len(c) <= 400 and c.count(HEAD) == 1 for c in found)
    assert [line for c in found for line in c.split("\n") if line.startswith("| riga")] == rows


@pytest.mark.parametrize("size,overlap", [(300, 50), (800, 100), (7, 6)])
def test_without_tables_it_cuts_as_recursive(size, overlap):
    assert chunk(PROSE, ChunkPolicy(size, overlap, "table")) == chunk(PROSE, ChunkPolicy(size, overlap, "recursive"))


def test_a_passage_takes_the_rows_that_fit_to_the_character():
    head, one, two, three = "|a|b|\n|-|-|", "|1|2|", "|3|4|", "|5|6|"
    assert cut("\n".join([head, one, two, three]), len(f"{head}\n{one}\n{two}")) == [
        f"{head}\n{one}\n{two}", f"{head}\n{three}",
    ]  # fmt: skip


def test_a_row_longer_than_the_size_is_cut_and_the_others_stay_whole():
    long = "| lunga | " + " ".join(f"parola{n}" for n in range(60)) + " |"
    found = cut("\n".join([HEAD, "| Eco | 150 km | 180 km |", long, "| Tour | 95 km | 115 km |"]), 120, 40)
    assert found[0] == f"{HEAD}\n| Eco | 150 km | 180 km |" and found[-1] == f"{HEAD}\n| Tour | 95 km | 115 km |"
    assert len(found) > 4 and all(len(c) <= 120 for c in found)
    assert " ".join(found[1:-1]) == long  # no overlap, no word lost


def test_a_row_that_does_not_fit_with_the_headings_goes_without_them():
    wide = "| Tour | " + "x" * 80 + " |"
    found = cut("\n".join([HEAD, "| Eco | 1 | 2 |", wide, "| Turbo | 3 | 4 |"]), len(wide), 30)
    assert found == [f"{HEAD}\n| Eco | 1 | 2 |", wide, f"{HEAD}\n| Turbo | 3 | 4 |"]


def test_text_before_a_table_shares_a_passage_only_with_a_row():
    text, row = "Le autonomie dei modelli sono queste.", "| Eco | 150 km | 180 km |"
    table = f"{HEAD}\n{row}\n| Tour | 95 km | 115 km |"
    together = f"{text}\n{HEAD}\n{row}"
    assert cut(f"{text}\n{table}", len(together))[0] == together
    assert cut(f"{text}\n{table}", len(together) - 1) == [text, table]


@pytest.mark.parametrize("overlap", [30, 100])
def test_text_before_a_table_that_does_not_fit_is_not_repeated(overlap):
    table = f"{HEAD}\n| Eco | {'x' * 60} | 180 km |"
    assert cut(f"Le autonomie dei modelli sono queste.\n\n{table}", len(table), overlap)[1:] == [table]


def test_the_overlap_does_not_begin_inside_a_table():
    table = f"{HEAD}\n| Eco | 150 km | 180 km |\n| Tour | 95 km | 115 km |"
    after = "Dati misurati su strada piana. " * 10
    found = cut(f"{table}\n\n{after}", 150, 70)
    assert found[0].startswith(table)
    assert len(found) > 2 and all("|" not in c for c in found[1:])


@pytest.mark.parametrize("end", ["", "\n"])
def test_headings_longer_than_the_size_lose_no_word(end):
    names = [f"colonna{n}" for n in range(30)]
    text = f"| {' | '.join(names)} |\n|{'---|' * 30}\n| riga | 1 |\n| ultima | 2 |{end}"
    found = cut(text, 100, 30)
    assert all(len(c) <= 100 for c in found)
    assert [word for c in found for word in c.split() if word.startswith("colonna")] == names
    assert found[-2:] == ["| riga | 1 |", "| ultima | 2 |"]


@pytest.mark.parametrize("size", [1, 2, 7, 20, 45, 90, 200])
@pytest.mark.parametrize("share", [0, 0.25, 0.9])
def test_whatever_the_text_nothing_is_lost_and_rows_are_in_one_passage(size, share):
    letters = iter(chr(0x4E00 + n) for n in range(5000))  # no character twice: each place is certain

    def some(n):
        return "".join(next(letters) for _ in range(n))

    def table(widths):
        return [f"|{some(3)}|{some(3)}|", "|---|---|", *(f"| {some(w)} | {some(w)} |" for w in widths)]

    tables = [table([5] * 20), table([5, 60, 5]), table([]), table([18, 5, 18, 5])]
    text = "\n\n".join(f"{some(30)}. {some(30)} {some(10)}\n\n" + "\n".join(t) for t in tables)
    found = cut(text, size, int(size * share))
    assert all(0 < len(c) <= size for c in found)
    assert {x for x in text if x >= "\u4e00"} == {x for c in found for x in c if x >= "\u4e00"}
    for row in (row for t in tables for row in t[2:] if len(row) <= size):
        [holder] = [c for c in found if row[2] in c]
        assert row in holder.split("\n")


def test_a_table_of_a_markdown_document_is_found_with_its_headings(index, docs):
    rows = [f"| modello{n} | {n} km | {n + 1} km |" for n in range(30)]
    path = write(docs, "a.md", "\n".join(["# Autonomie", "", HEAD, *rows]), "2025-03-10")
    assert run(index, docs, path, policy=ChunkPolicy(300, 50, "table")).indexed_chunks > 3
    for n in (0, 15, 29):
        [found] = index.nearest(WordEmbeddings().embed_query(f"modello{n}"), 1)
        assert HEAD in found.content and rows[n] in found.content


def test_the_chunking_in_use_is_the_one_chosen_by_measure():  # docs/chunking.md
    assert module.CHUNKING == ChunkPolicy(1200, 100, "table")


def test_an_index_made_with_another_chunking_goes_on_working(index, docs):
    assert module.CHUNKING != ChunkPolicy(300, 50, "fixed")
    path = write(docs, "a.md", LONG + "\n\nLa mensa apre alle 12.")
    run(index, docs, path, policy=ChunkPolicy(300, 50, "fixed"))
    found = Retriever(index, WordEmbeddings(), 0.1).search("mensa apre")
    segments = {c.id: {Segment(c.source_ref, c.date, c.content)} for c in found}
    [one] = check(f"«La mensa apre alle 12.» [{found[0].id}]", segments)
    assert one.citation is not None and one.citation.source_ref == "a.md"


@pytest.mark.parametrize("text", ["", " \n\n ", "\u200b"])
def test_no_text_no_segment(text):
    assert chunk(text, ChunkPolicy()) == []


@pytest.mark.parametrize("bad", [{"size": 0}, {"overlap": -1}, {"size": 10, "overlap": 10}, {"strategy": "x"}])
def test_policy_not_valid(bad):
    with pytest.raises(ValueError):
        ChunkPolicy(**bad)


def test_a_missing_path_is_an_error_and_the_other_counts(index, docs):
    good, missing = write(docs, "a.md", "Ciao mondo"), str(docs / "no.md")
    report = run(index, docs, good, missing)
    assert (report.indexed_files, report.indexed_chunks) == (1, 1) == (len(index.documents()), len(index))
    assert list(report.errors) == [missing]


def test_no_paths():
    assert ingest([]) == IngestReport(0, 0, {})


def test_a_file_indexed_again_leaves_no_earlier_segment(index, docs):
    run(index, docs, write(docs, "a.md", LONG), policy=ChunkPolicy(300, 50))
    assert len(index) > 3
    assert run(index, docs, write(docs, "a.md", "Corto.")).indexed_chunks == 1
    assert len(index) == 1


def test_a_date_taken_away_leaves_the_index(index, docs):
    vector, after = WordEmbeddings().embed_query("Ciao"), date(2024, 1, 1)
    run(index, docs, write(docs, "a.md", "Ciao", "2025-01-01"))
    assert len(index.nearest(vector, 5, after=after)) == 1
    run(index, docs, write(docs, "a.md", "Ciao"))
    assert [(d.source_ref, d.date) for d in index.documents()] == [("a.md", None)]
    assert len(index.nearest(vector, 5)) == 1 and index.nearest(vector, 5, after=after) == []


def test_a_file_that_became_bad_leaves_no_segment(index, docs):
    run(index, docs, write(docs, "a.md", "Ciao", "2025-01-01"))
    assert run(index, docs, write(docs, "a.md", "Ciao", "ieri")).indexed_files == 0
    assert len(index) == 0


def test_dates(index, docs):
    dated, plain = write(docs, "dated.md", "Uno", "2025-03-10"), write(docs, "plain.md", "Due")
    wrong = [write(docs, f"w{i}.md", "Tre", day) for i, day in enumerate(["2025-02-30", "10/03/2025", "20250310", "2025-3-1"])]
    report = run(index, docs, dated, plain, *wrong)
    assert [(d.source_ref, d.date) for d in index.documents()] == [("dated.md", date(2025, 3, 10)), ("plain.md", None)]
    assert report.indexed_files == 2 and sorted(report.errors) == wrong


@pytest.mark.parametrize(
    "header", ["title: X\ndate:2025-03-10", "date:2025-03-10", "title:X\nDate :2025-03-10", 'title: X\n"date":"2025-03-10"']
)
def test_a_date_with_no_space_after_the_colon(index, docs, header):
    path = docs / "orari.md"
    path.write_text(f"---\n{header}\n---\nApre alle 9.", encoding="utf-8")
    assert run(index, docs, str(path)).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Apre alle 9."), 5)
    assert (found.date, found.content) == (date(2025, 3, 10), "Apre alle 9.")


@pytest.mark.parametrize("text", ["---\ntitle: X\ndate:domani\n---\nCorpo", "---\ndate:2025-03-10\nCorpo"])
def test_a_date_with_no_space_that_cannot_be_read_is_an_error(index, docs, text):
    path = docs / "orari.md"
    path.write_text(text, encoding="utf-8")
    assert list(run(index, docs, str(path)).errors) == [str(path)] and len(index) == 0


@pytest.mark.parametrize(
    "header",
    ["title: X\n  date: 2025-03-10", "title: X\n- date: 2025-03-10", "title: X\n\t- Date:2025-03-10", "  date: 2025-03-10",
     "- date: 2025-03-10", "- title: X\n  date: 2025-03-10", "meta:\n  a: b\ntitle: X\n  date: 2025-03-10"],
)  # fmt: skip
def test_a_date_out_of_its_place_is_an_error(index, docs, header):
    path = docs / "orari.md"
    path.write_text(f"---\n{header}\n---\nCorpo", encoding="utf-8")
    [error] = run(index, docs, str(path)).errors.values()
    assert "start of a line" in error and len(index) == 0


def test_a_date_out_of_its_place_in_a_header_left_open_is_an_error(index, docs):
    path = docs / "orari.md"
    path.write_text("---\ntitle: X\n  date: 2025-03-10\nCorpo", encoding="utf-8")
    [error] = run(index, docs, str(path)).errors.values()
    assert "no end" in error


@pytest.mark.parametrize(
    "header,expected",
    [("title: X\nmeta:\n  date: 2020-01-01", None), ("title: X\nmeta: # altro\n  a: b\n  date: 2020-01-01", None),
     ("title: X\nevents:\n- date: 2020-01-01", None), ("title: X\nnote: |\n  date: da definire", None),
     ("date: 2025-03-10\n  date: 2020-01-01", date(2025, 3, 10)), ("title: X\n  update: 2020-01-01", None)],
)  # fmt: skip
def test_a_date_under_another_name_is_not_of_the_document(index, docs, header, expected):
    path = docs / "orari.md"
    path.write_text(f"---\n{header}\n---\nCorpo", encoding="utf-8")
    assert run(index, docs, str(path)).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert (found.date, found.content) == (expected, "Corpo")


@pytest.mark.parametrize("text", ["---\nUn esempio:\n\n  date: x\n\ncome sopra.\n---\nCorpo", "---\n- date: x\n\nCorpo"])
def test_a_date_among_prose_is_text(index, docs, text):
    path = docs / "orari.md"
    path.write_text(text, encoding="utf-8")
    assert run(index, docs, str(path)).errors == {}
    assert index.documents()[0].date is None


BEFORE = ["\n", "\n \n\t\n", " ", "\u200b", "\ufeff\n"]


@pytest.mark.parametrize("before", BEFORE)
def test_a_header_after_nothing_that_is_seen(index, docs, before):
    path = docs / "orari.md"
    path.write_text(f"{before}---\ndate: 2025-03-10\n---\nCorpo", encoding="utf-8")
    assert run(index, docs, str(path)).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert (found.date, found.content) == (date(2025, 3, 10), "Corpo")


@pytest.mark.parametrize("text", [*(f"{b}---\ndate: boh\n---\nCorpo" for b in BEFORE), " ---\n date: 2025-03-10\n ---\nCorpo"])
def test_a_wrong_date_after_nothing_that_is_seen_is_an_error(index, docs, text):
    path = docs / "orari.md"
    path.write_text(text, encoding="utf-8")
    assert list(run(index, docs, str(path)).errors) == [str(path)] and len(index) == 0


@pytest.mark.parametrize("text", ["\n---\nUna frase.\n---\nCorpo", "\n\nCorpo", "Prima\n---\ndate: x\n---\nCorpo"])
def test_text_after_an_empty_line_is_kept(index, docs, text):
    path = docs / "orari.md"
    path.write_text(text, encoding="utf-8")
    assert run(index, docs, str(path)).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert (found.date, found.content) == (None, text.strip())


@pytest.mark.parametrize("text", ["Orario:9-12", "Vedi https://x.it", "update:2025-03-10"])
def test_other_words_with_a_colon_between_two_rules_are_text(index, docs, text):
    path = docs / "orari.md"
    path.write_text(f"---\n{text}\n---\nCorpo", encoding="utf-8")
    assert run(index, docs, str(path)).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert found.date is None and text in found.content


@pytest.mark.parametrize("text", ["---\ntitle: X\n---\nCorpo", "---\ndate: '2025-03-10'\n---\nCorpo", "---\nnon chiusa\nCorpo"])
def test_headers(index, docs, text):
    assert run(index, docs, write(docs, "a.md", text)).errors == {}


def between_rules(index, docs, block):
    path = write(docs, "a.md", f"---\n{block}\n---\nCorpo")
    return run(index, docs, path)


@pytest.mark.parametrize(
    "header",
    ["data: 2025-03-10", "Data: 2025-03-10", "title: X\ndata:2025-03-10", 'titolo: X\n"data": "2025-03-10"',
     "date: 2025-03-10\ndata: 2025-03-10"],
)  # fmt: skip
def test_the_italian_name_of_the_date(index, docs, header):
    assert between_rules(index, docs, header).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert (found.date, found.content) == (date(2025, 3, 10), "Corpo")


@pytest.mark.parametrize(
    "header",
    ["data: 10/03/2025", "data: 10 marzo 2025", "title: X\ndata:", "date: 2025-03-10\ndata: 2024-01-01",
     "date: 2025-03-10\ndate: 2024-01-01", "title: X\n  data: 2025-03-10", "- data: 2025-03-10",
     "title: X\ndate = 2025-03-10", "data = 10/03/2025", "**Data:** 2025-03-10", "**date**: 2025-03-10",
     "__Data:__ 2025-03-10", "__Data__: 2025-03-10", 'data = "2025-03-10"', "title: X\n  data = 2025-03-10",
     "- **Data:** 2025-03-10\n- **Luogo:** Roma", "date: 2025-03-10\n**Data:** 2024-01-01",
     "**Luogo:** Roma\n**Data:** lunedì 10 marzo 2025", "- **Luogo:** Roma\n- **Data:** lunedì 10 marzo 2025",
     "* **Data:** 2025-03-10\n* **Luogo:** Roma", "title: X\n* data: 2025-03-10", "+ luogo: Roma\n+ data: 2025-03-10",
     "title: X\n  * data: 2025-03-10", "**Data: 2025-03-10**", "**Data:** **2025-03-10**", "***Data:*** 2025-03-10",
     "**Data :** 2025-03-10", "**Data** = 2025-03-10", "**Data**: `2025-03-10`", "_Data: 10 marzo 2025_", "**Data:** 10/03/2025\n**Luogo:** Roma", "titolo = X\ndata = 2025-03-10"],
)  # fmt: skip
def test_a_date_that_cannot_be_taken_is_an_error(index, docs, header):
    [why] = between_rules(index, docs, header).errors.values()
    assert "2025-03-10" in why and len(index) == 0


@pytest.mark.parametrize(
    "header", ["title: X\ndata di pubblicazione: 2025-03-10", "title: X\ncreated: 2025-03-10", "title: X\nmeta:\n  data: 2020-01-01",
               "title: X\nnote: |\n  data = 2020-01-01", "title: X\n_data: 2020-01-01"]
)  # fmt: skip
def test_what_is_not_the_date_of_the_document(index, docs, header):
    assert between_rules(index, docs, header).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert (found.date, found.content) == (None, "Corpo")


def test_a_line_that_goes_on_does_not_change_the_date(index, docs):
    assert between_rules(index, docs, "date: 2025-03-10\nnote: chiuso\n  data = 5 giorni").errors == {}
    assert index.documents()[0].date == date(2025, 3, 10)


@pytest.mark.parametrize(
    "block", ["Verbale della riunione.\n**Data:** 2025-03-10", "**Luogo:** Roma", "Totale = 5", "data = da definire", "title: X\n**Luogo:** Roma", "* Portare il pane.\n* data: 2025-03-10",
              "**Data:** da definire", "* data: da definire", "Si parte il 10.\n**Data: 2025-03-10**"]
)
def test_text_between_two_rules_stays_text(index, docs, block):
    assert between_rules(index, docs, block).errors == {}
    [found] = index.nearest(WordEmbeddings().embed_query("Corpo"), 5)
    assert found.date is None and block in found.content


def test_a_date_in_a_list_under_another_name_is_text(index, docs):
    assert between_rules(index, docs, "title: X\nincontri:\n* data: 2020-01-01").errors == {}
    assert index.documents()[0].date is None


def test_an_italian_date_in_a_header_left_open_is_an_error(index, docs):
    [why] = run(index, docs, write(docs, "a.md", "---\ndata: 2025-03-10\nCorpo")).errors.values()
    assert "no end" in why and len(index) == 0


@pytest.mark.parametrize("line", ["a" + " " * 50_000 + "b", "**a" + " " * 50_000, " " * 50_000 + "x", "_" * 50_000, "**" + "a " * 25_000, "* " + "a_" * 25_000])
def test_a_long_line_between_two_rules_is_read_at_once(line):
    begun = time.process_time()
    assert module._OTHER.match(line) is None
    assert time.process_time() - begun < 1


def test_a_document_indexed_without_its_date_gets_it(index, docs, monkeypatch):
    path = write(docs, "a.md", "---\ntitle: X\ndata: 2025-03-10\n---\nCorpo")
    with monkeypatch.context() as before:  # as when `data` was not read
        before.setattr(module, "_header", lambda text: (None, "Corpo"))
        run(index, docs, path)
    assert [d.date for d in index.documents()] == [None]
    run(index, docs, path)
    assert [d.date for d in index.documents()] == [date(2025, 3, 10)]


@pytest.mark.parametrize("name,content", [("a.pdf", b"x"), ("a.md", b"\xff\xfe\x00"), ("a.md", b"  \n"), ("a.md", b"---\ntitle: x\n---\n")])
def test_files_that_cannot_be_indexed(index, docs, name, content):
    (docs / name).write_bytes(content)
    report = run(index, docs, str(docs / name))
    assert report.indexed_files == 0 and len(report.errors) == 1


def test_documents_are_named_from_the_folder(index, docs):
    run(index, docs, write(docs, "a.md", "Uno"), write(docs, "hr/a.md", "Due"))
    assert [d.source_ref for d in index.documents()] == ["a.md", "hr/a.md"]
    assert {c.id for c in index.nearest(WordEmbeddings().embed_query("Uno"), 5)} == {"a.md#0", "hr/a.md#0"}


def test_an_unchanged_document_is_not_embedded_again(index, docs):
    words = WordEmbeddings()
    path = write(docs, "a.md", "Ciao")
    assert run(index, docs, path, embeddings=words) == run(index, docs, path, embeddings=words)
    assert len(words.asked) == 1


def test_a_service_that_fails_leaves_the_document_as_it_was(index, docs):
    path = write(docs, "a.md", "Ciao")
    run(index, docs, path)
    write(docs, "a.md", "Addio")
    assert list(run(index, docs, path, embeddings=WordEmbeddings(fails=True)).errors) == [path]
    assert index.nearest(WordEmbeddings().embed_query("Ciao"), 1)[0].content == "Ciao"


def test_the_index_stays_and_belongs_to_its_model(tmp_path, docs, index):
    DocumentIndex(tmp_path / "index", "words")
    assert len(DocumentIndex(tmp_path / "index", "words")) == 0
    run(index, docs, write(docs, "a.md", "Ciao"))
    assert len(DocumentIndex(tmp_path / "index", "words")) == 1
    with pytest.raises(EmbeddingMismatch, match="indexed with words, not with other"):
        DocumentIndex(tmp_path / "index", "other")
    assert len(DocumentIndex(tmp_path / "index", "other", anew=True)) == 0
    assert len(DocumentIndex(tmp_path / "index", "words")) == 1  # nothing took its place


def test_an_empty_index_takes_the_new_model(tmp_path):
    DocumentIndex(tmp_path / "i", "a")
    DocumentIndex(tmp_path / "i", "b")
    (tmp_path / "file").write_text("x")
    with pytest.raises(IndexUnusable):
        DocumentIndex(tmp_path / "file", "a", anew=True)


@pytest.fixture
def command(monkeypatch, docs):
    monkeypatch.setenv("IRIS_DOCS", str(docs))
    words = WordEmbeddings()
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: words)
    return words


def test_command_follows_the_folder(command, docs, capsys):
    write(docs, "a.md", "Uno"), write(docs, "b.md", "Due"), write(docs, ".nascosto/c.md", "Tre")
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "sent to OpenAI" in out and "2 files indexed, 2 segments" in out
    (docs / "a.md").unlink()
    assert main([]) == 0
    assert "removed: a.md" in capsys.readouterr().out
    assert [d.source_ref for d in DocumentIndex(load_settings().index_path, "words").documents()] == ["b.md"]


def test_command_tells_what_failed(command, docs, capsys):
    assert main([write(docs, "a.md", "Uno"), str(docs / "no.md")]) == 1
    seen = capsys.readouterr()
    assert "1 files indexed" in seen.out and "no.md: No such file" in seen.err


def test_command_with_another_model(command, docs, capsys):
    path = write(docs, "a.md", "Uno")
    assert main([]) == 0
    command.name = "other"
    assert main([path]) == 1 and "index them again" in capsys.readouterr().err
    assert main([]) == 0


@pytest.mark.parametrize("value", ["2", "-1.5", "molto", "nan", "0,3"])
def test_threshold_not_valid(monkeypatch, value, capsys):
    monkeypatch.setenv("IRIS_RETRIEVAL_MIN_SCORE", value)
    with pytest.raises(ConfigError, match="IRIS_RETRIEVAL_MIN_SCORE"):
        load_settings()
    assert main([]) == 1


def test_settings(monkeypatch):
    settings = load_settings()
    assert settings.embedding_model == "text-embedding-3-small" and settings.retrieval_min_score == 0.3
    monkeypatch.setenv("IRIS_EMBEDDING_MODEL", "m"), monkeypatch.setenv("IRIS_RETRIEVAL_MIN_SCORE", "-0.2")
    monkeypatch.setenv("IRIS_PROVIDER", "anthropic"), monkeypatch.setenv("OPENAI_API_KEY", "k")
    settings = load_settings()
    assert (settings.embedding_model, settings.retrieval_min_score, settings.embedding_key) == ("m", -0.2, "k")


def test_embeddings_need_a_key(docs, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_DOCS", str(docs))
    assert main([]) == 1 and "OPENAI_API_KEY is not set" in capsys.readouterr().err


def test_openai_embeddings_in_batches_and_in_order():
    from types import SimpleNamespace as N

    class Client:
        asked = []

        @property
        def embeddings(self):
            return self

        def create(self, **request):
            self.asked.append(request)
            return N(data=[N(index=i, embedding=[float(t)]) for i, t in reversed(list(enumerate(request["input"])))])

    real = OpenAIEmbeddings(load_settings(), client=Client())
    assert real.embed_documents([str(i) for i in range(230)]) == [[float(i)] for i in range(230)]
    assert [len(r["input"]) for r in Client.asked] == [100, 100, 30] and Client.asked[0]["model"] == real.name
    assert real.embed_query("7") == [7.0]
