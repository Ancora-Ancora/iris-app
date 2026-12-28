"""PDFs and images among the documents: pages, dates in the names, Readings paid once."""

import shutil
from datetime import date

import pytest

from iris.config import load_settings
from iris.harness import multimodal
from iris.harness.gateway import ProviderError
from iris.harness.multimodal import Readings
from iris.harness.scripted import ScriptedProvider, answer
from iris.rag import ingest as module
from iris.rag.index import DocumentIndex
from iris.rag.ingest import date_in, ingest, main
from iris.rag.scripted import WordEmbeddings
from iris.schemas.knowledge import Chunk, ChunkPolicy
from tests.draw_fixtures import MEDIA, pdf, prose, scanned

DOWN = ProviderError("the text of the vendor")


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "docs").mkdir()
    return tmp_path / "docs"


@pytest.fixture
def desk(tmp_path, docs):
    class Desk:
        index = DocumentIndex(tmp_path / "index", "words")
        words = WordEmbeddings()
        readings = Readings(tmp_path / "readings")

        def add(self, name, source=None, data=None):
            (docs / name).write_bytes(data if source is None else (MEDIA / source).read_bytes())
            return str(docs / name)

        def run(self, *paths, model=(), name="m", **more):
            self.provider = ScriptedProvider(list(model) or [answer("no")])
            return ingest(
                list(paths), index=self.index, embeddings=self.words, root=docs,
                provider=self.provider, model=name, readings=self.readings, **more,
            )  # fmt: skip

        def find(self, text, k=20):
            return self.index.nearest(self.words.embed_query(text), k)

    return Desk()


def test_a_pdf_is_found_with_its_page(desk, docs):  # AC4
    (docs / "nota.md").write_text("La mensa apre alle 12.")
    long = [prose([f"Riga {n} della pagina {page}" for n in range(30)]) for page in (1, 2)]
    path = desk.add("x.pdf", data=pdf(long))
    report = desk.run(path, str(docs / "nota.md"), policy=ChunkPolicy(200, 40))
    assert report.indexed_files == 2 and not report.errors and desk.provider.requests == []
    found = sorted((c for c in desk.find("Riga pagina", 50) if c.source_ref == "x.pdf"), key=lambda c: c.position)
    assert [c.id for c in found] == [f"x.pdf#{n}" for n in range(len(found))]
    assert {c.page for c in found} == {1, 2} and [c.page for c in found] == sorted(c.page for c in found)
    for c in found:
        assert f"pagina {3 - c.page}" not in c.content and not c.seen
    (note,) = (c for c in desk.find("mensa") if c.source_ref == "nota.md")
    assert note.page is None and not note.seen


def test_a_scan_is_read_once(desk, monkeypatch):
    path = desk.add("s.pdf", "scansione.pdf")
    report = desk.run(path, model=[answer("Uno"), answer("Distanza: 115 km"), answer("Tre")])
    assert report.indexed_chunks == 3 and len(desk.provider.requests) == 3
    (found,) = desk.find("Distanza: 115 km", 1)
    assert (found.page, found.seen, found.id) == (2, True, "s.pdf#1")
    embedded = len(desk.words.asked)
    monkeypatch.setattr(multimodal, "Pdf", lambda data: pytest.fail("the file is opened"))
    again = desk.run(path)
    assert (again.indexed_files, again.indexed_chunks) == (1, 3)
    assert desk.provider.requests == [] and len(desk.words.asked) == embedded


def test_an_image_has_no_page(desk):
    path = desk.add("appunti (1).png", "appunti.png")
    desk.run(path, model=[answer("Comprare il pane")])
    (found,) = desk.find("pane")
    assert (found.source_ref, found.page, found.seen) == ("appunti (1).png", None, True)


def test_a_changed_scan_that_cannot_be_read_keeps_its_segments(desk):
    path = desk.add("s.pdf", "scansione.pdf")
    desk.run(path, model=[answer("Uno"), answer("Due"), answer("Tre")])
    desk.add("s.pdf", data=pdf([scanned(["altro"])]))
    report = desk.run(path, model=[DOWN])
    assert "could not be reached" in report.errors[path] and "vendor" not in report.errors[path]
    assert [c.content for c in desk.find("Due", 1)] == ["Due"]
    cut = desk.run(path, model=[answer("  ")])
    assert "no text" in cut.errors[path] and len(desk.find("Due")) == 3


def test_a_file_that_is_no_longer_a_document_leaves_no_segment(desk):
    path = desk.add("x.pdf", "lineare.pdf")
    desk.run(path)
    assert desk.find("x")
    desk.add("x.pdf", data=b"%PDF-1.4 rotto")
    assert "damaged" in desk.run(path).errors[path]
    assert desk.find("x") == []


def test_two_failures_in_a_row_stop_the_model_and_not_the_rest(desk, docs):
    paths = [desk.add(f"{n}.pdf", data=pdf([scanned([str(n)])])) for n in range(3)]
    plain = desk.add("z.pdf", "lineare.pdf")
    (docs / "nota.md").write_text("Ciao")
    report = desk.run(*paths, plain, str(docs / "nota.md"), model=[DOWN])
    assert len(desk.provider.requests) == 2
    assert report.indexed_files == 2 and "not tried" in report.errors[paths[2]]


def test_another_model_or_another_cut_reads_the_file_again(desk):
    path = desk.add("a.png", "appunti.png")
    desk.run(path, model=[answer("Uno")])
    desk.run(path, policy=ChunkPolicy(50, 0))
    assert desk.provider.requests == [] and desk.find("x")[0].content == "Uno"  # cut again, not read
    desk.run(path, model=[answer("Due")], name="m2")
    assert [c.content for c in desk.find("x")] == ["Due"]


@pytest.mark.parametrize(
    ("name", "day"),
    [
        ("verbale-2023-11-28.pdf", date(2023, 11, 28)),
        ("2024-01-05 verbale 2024-01-05.png", date(2024, 1, 5)),
        ("scheda.pdf", None),
        ("x-2023-02-30.pdf", None),
        ("da 2023-01-01 a 2023-12-31.pdf", None),
        ("12023-11-28.pdf", None),
        ("2023-11-281.pdf", None),
    ],
)
def test_the_date_in_a_name(name, day):
    assert date_in(name) == day


def test_segments_have_the_date_of_the_name(desk):
    desk.run(desk.add("verbale-2023-11-28.pdf", "lineare.pdf"), desk.add("scheda.pdf", "lineare.pdf"))
    assert {c.source_ref: c.date for c in desk.find("x")} == {
        "verbale-2023-11-28.pdf": date(2023, 11, 28), "scheda.pdf": None,
    }  # fmt: skip


def test_an_index_of_the_version_before_opens(desk):
    desk.index.replace("a.md", [Chunk("a.md#0", "Ciao", "a.md", 0)], desk.words.embed_documents(["Ciao"]), "d")
    ((kept),) = desk.index._metadatas()
    assert set(kept) == {"source", "position", "digest", "of"}  # as they were written before pages
    (found,) = desk.find("Ciao")
    assert (found.page, found.seen) == (None, False)


@pytest.fixture
def command(monkeypatch, docs):
    monkeypatch.setenv("IRIS_DOCS", str(docs))
    monkeypatch.setenv("IRIS_MODEL", "un-modello")
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: WordEmbeddings())

    def use(*steps):
        provider = ScriptedProvider(list(steps))
        monkeypatch.setattr(module, "create_provider", lambda settings: provider)
        return provider

    return use


def names():
    return [d.source_ref for d in DocumentIndex(load_settings().index_path, "words").documents()]


def test_the_command_says_the_pages_before_sending_them(command, docs, capsys, monkeypatch):
    shutil.copy(MEDIA / "scansione.pdf", docs / "s.pdf")
    shutil.copy(MEDIA / "lineare.pdf", docs / "x.pdf")
    provider = command(answer("Uno"))
    said = []
    ask = provider.complete
    provider.complete = lambda *given: (said.append(capsys.readouterr().out), ask(*given))[1]
    assert main([]) == 0
    assert "3 pages are sent to the model (un-modello) to be read" in said[0]
    assert names() == ["s.pdf", "x.pdf"]
    provider = command(DOWN)
    assert main([]) == 0
    assert "sent to the model" not in capsys.readouterr().out
    assert main(["--anew"]) == 0  # the Readings are kept
    assert provider.requests == [] and "sent to the model" not in capsys.readouterr().out


def test_the_command_needs_no_model_without_pages_to_look_at(command, docs, monkeypatch):
    shutil.copy(MEDIA / "lineare.pdf", docs / "x.pdf")
    monkeypatch.setattr(module, "create_provider", lambda settings: pytest.fail("a model is asked for"))
    assert main([]) == 0


def test_too_many_pages_change_nothing(command, docs, capsys):
    (docs / "a.md").write_text("Ciao")
    assert main([]) == 0
    (docs / "a.md").unlink()
    (docs / "s.pdf").write_bytes(pdf([scanned([str(n)]) for n in range(60)]))
    provider = command(answer("Uno"))
    capsys.readouterr()
    for arguments in ([], ["--anew"], ["--max-pages", "59"]):
        assert main(arguments) == 1
        seen = capsys.readouterr()
        assert "60 pages" in seen.err and "--max-pages" in seen.err and "sent to" not in seen.out
        assert provider.requests == [] and names() == ["a.md"]
    assert main(["--max-pages", "60"]) == 0
    assert len(provider.requests) == 60 and names() == ["s.pdf"]


def test_a_rebuild_whose_pages_fail_keeps_the_index_there_was(command, docs, capsys, monkeypatch):
    shutil.copy(MEDIA / "scansione.pdf", docs / "s.pdf")
    command(answer("Uno"))
    assert main([]) == 0
    monkeypatch.setenv("IRIS_MODEL", "un-altro")
    command(DOWN)
    assert main(["--anew"]) == 1
    assert "the index is the one of before" in capsys.readouterr().err and names() == ["s.pdf"]


@pytest.mark.parametrize("wrong", ["0", "-1", "x"])
def test_max_pages_not_valid(wrong):
    with pytest.raises(SystemExit) as stop:
        main(["--max-pages", wrong])
    assert stop.value.code == 2


def test_a_pdf_damaged_inside_a_page_does_not_stop_the_others(desk, docs):
    (docs / "nota.md").write_text("La mensa apre alle 12.")
    data = (MEDIA / "lineare.pdf").read_bytes().replace(b"/Type1/BaseFont", b"/Type1\x98BaseFont")
    broken = desk.add("rotto.pdf", data=data)
    report = desk.run(broken, str(docs / "nota.md"))
    assert report.indexed_files == 1 and "damaged" in report.errors[broken]


def test_a_page_in_two_files_is_announced_once(command, docs, capsys):
    shutil.copy(MEDIA / "scansione.pdf", docs / "a.pdf")
    shutil.copy(MEDIA / "scansione.pdf", docs / "copia.pdf")
    provider = command(answer("Uno"))
    assert main(["--max-pages", "3"]) == 0
    assert "3 pages are sent to the model" in capsys.readouterr().out
    assert len(provider.requests) == 3 and names() == ["a.pdf", "copia.pdf"]


def test_another_chunking_cuts_every_document_again_and_sends_no_page(command, docs, capsys, monkeypatch):
    shutil.copy(MEDIA / "scansione.pdf", docs / "s.pdf")
    (docs / "nota.md").write_text("La mensa apre alle 12. " * 20)
    command(answer("Una riga letta. " * 20))
    assert main([]) == 0

    def cut():
        index = DocumentIndex(load_settings().index_path, "words")
        try:
            return {name: segments for name, (_, segments) in index.digests().items()}
        finally:
            index.close()

    before = cut()
    capsys.readouterr()
    monkeypatch.setattr(module, "CHUNKING", ChunkPolicy(100, 0, "table"))
    provider = command(DOWN)
    assert main([]) == 0
    after = cut()
    assert set(after) == {"s.pdf", "nota.md"} and all(after[name] > before[name] for name in after)
    assert provider.requests == [] and "sent to the model" not in capsys.readouterr().out


def test_every_other_indexing_uses_the_same_chunking(desk, docs, monkeypatch):
    (docs / "nota.md").write_text("La mensa apre alle 12. " * 20)
    monkeypatch.setattr(module, "CHUNKING", ChunkPolicy(100, 0))
    desk.run(str(docs / "nota.md"))
    assert all(len(c.content) <= 100 for c in desk.find("mensa"))
