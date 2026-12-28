"""The index on disk while others read it, when it is damaged, and when the embeddings fail."""

import subprocess
import sys

import pytest

from iris.config import load_settings
from iris.rag import index as index_module
from iris.rag import ingest as module
from iris.rag.documents import Documents
from iris.rag.index import DocumentIndex, EmbeddingMismatch, IndexUnusable
from iris.rag.ingest import ingest, main
from iris.rag.scripted import WordEmbeddings
from iris.schemas.knowledge import ChunkPolicy

ANOTHER_PROGRAM = """
import sys
from pathlib import Path
from iris.rag import ingest
from iris.rag.scripted import WordEmbeddings
words = WordEmbeddings()
words.name = sys.argv[1]
ingest.embeddings_from_config = lambda settings: words
sys.exit(ingest.main(sys.argv[2:]))
"""


@pytest.fixture
def docs(tmp_path, monkeypatch):
    folder = tmp_path / "docs"
    folder.mkdir()
    monkeypatch.setenv("IRIS_DOCS", str(folder))
    monkeypatch.setenv("IRIS_EMBEDDING_MODEL", "words")
    return folder


@pytest.fixture
def words(monkeypatch):
    words = WordEmbeddings()
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: words)
    return words


def elsewhere(*arguments, model="words"):
    done = subprocess.run([sys.executable, "-c", ANOTHER_PROGRAM, model, *arguments], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def texts(retriever, query):
    return [c.content for c in retriever.search(query)]


def names():
    return [d.source_ref for d in DocumentIndex(load_settings().index_path, "words").documents()]


@pytest.mark.parametrize("anew", [False, True])
def test_an_open_program_searches_what_another_one_indexed(docs, words, anew):
    (docs / "a.md").write_text("gatto nero")
    assert main([]) == 0
    documents = Documents(load_settings(), words)
    retriever = documents.now().retriever
    assert texts(retriever, "gatto") == ["gatto nero"]
    (docs / "a.md").write_text("cane bianco")
    (docs / "b.md").write_text("gatto rosso")
    elsewhere(*["--anew"] * anew)
    assert texts(retriever, "gatto") == ["gatto rosso"] and texts(retriever, "cane") == ["cane bianco"]
    assert [d.source_ref for d in documents.now().documents] == ["a.md", "b.md"]


def test_an_index_deleted_and_made_again(docs, words, tmp_path):
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    documents = Documents(load_settings(), words)
    assert documents.now().documents
    load_settings().index_path.rename(tmp_path / "gone")
    assert documents.now().documents == ()
    (docs / "a.md").rename(docs / "c.md")
    elsewhere()
    assert [d.source_ref for d in documents.now().documents] == ["c.md"]


def test_reading_writes_nothing_and_a_rebuild_shows_when_it_is_whole(docs, words):
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    folder = load_settings().index_path
    other = WordEmbeddings()
    other.name = "other"
    rebuilt = DocumentIndex(folder, "other", anew=True)
    ingest([str(docs / "a.md")], index=rebuilt, embeddings=other, root=docs)
    assert names() == ["a.md"]  # the old one, until the end
    with pytest.raises(EmbeddingMismatch):
        DocumentIndex(folder, "other")
    rebuilt.commit()
    assert [d.source_ref for d in DocumentIndex(folder, "other").documents()] == ["a.md"]
    with pytest.raises(EmbeddingMismatch):
        names()
    assert len([p for p in folder.iterdir() if p.is_dir()]) == 1
    DocumentIndex(folder / "never", "words").documents()
    assert not (folder / "never").exists()


def test_a_new_model_whose_embeddings_fail_keeps_the_old_index(docs, words, monkeypatch):
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    failing = WordEmbeddings(fails=True)
    failing.name = "other"
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: failing)
    assert main([]) == 1
    assert names() == ["a.md"]


def damage_file(folder):
    for path in folder.rglob("chroma.sqlite3"):
        path.write_bytes(b"garbage" * 1000)


def damage_marker(folder):
    (folder / "current.json").write_text("{")


@pytest.mark.parametrize("damage", [damage_file, damage_marker])
def test_a_damaged_index_is_made_again_by_the_command(docs, words, damage, capsys):
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    damage(load_settings().index_path)
    with pytest.raises(IndexUnusable, match="iris.rag.ingest"):
        DocumentIndex(load_settings().index_path, "words")
    assert main([str(docs / "a.md")]) == 1
    assert main([]) == 0 and names() == ["a.md"]


def test_a_document_of_many_segments(docs, words, monkeypatch, capsys):
    monkeypatch.setattr(index_module, "_largest_batch", lambda client: 7)
    monkeypatch.setattr(module, "CHUNKING", ChunkPolicy(800, 100))
    (docs / "a.md").write_text("gatto " * 5000)
    (docs / "b.md").write_text("cane")
    assert main([]) == 0
    [long, short] = DocumentIndex(load_settings().index_path, "words").documents()
    assert long.segments > 30 and short.segments == 1


def test_a_document_written_in_part_is_indexed_again(docs, words, monkeypatch):
    index = DocumentIndex(load_settings().index_path, "words")
    monkeypatch.setattr(index_module, "_largest_batch", lambda client: 7)
    (docs / "a.md").write_text("gatto " * 5000)
    whole = ingest([str(docs / "a.md")], index=index, embeddings=words, root=docs).indexed_chunks
    index._segments.delete(ids=[f"a.md#{i}" for i in range(7, whole)])
    ingest([str(docs / "a.md")], index=index, embeddings=words, root=docs)
    assert len(index) == whole


def test_errors_of_chroma_while_writing_are_ours(docs, words, monkeypatch, capsys):
    (docs / "a.md").write_text("gatto")

    def broken(client):
        raise RuntimeError("inside")

    monkeypatch.setattr(index_module, "_largest_batch", broken)
    assert main([]) == 1
    assert "RuntimeError" in capsys.readouterr().err


class Picky(WordEmbeddings):
    """It refuses the texts with this word."""

    def embed_documents(self, texts):
        if any("vietato" in t for t in texts):
            self.fails = True
        try:
            return super().embed_documents(texts)
        finally:
            self.fails = False


def test_a_refused_text_is_an_error_of_its_document(docs, monkeypatch, capsys):
    picky = Picky()
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: picky)
    for name, text in {"a": "uno", "b": "vietato", "c": "tre"}.items():
        (docs / f"{name}.md").write_text(text)
    assert main([]) == 1
    seen = capsys.readouterr()
    assert "2 files indexed" in seen.out and "b.md: " in seen.err and names() == ["a.md", "c.md"]


def test_a_service_that_is_down_is_not_asked_for_every_document(docs):
    down = WordEmbeddings(fails=True)
    paths = []
    for i in range(6):
        paths.append(str(docs / f"{i}.md"))
        (docs / f"{i}.md").write_text(f"testo {i}")
    asked = []
    down.embed_documents = lambda texts, real=down.embed_documents: (asked.append(1), real(texts))[1]
    report = ingest(paths, index=DocumentIndex(load_settings().index_path, "words"), embeddings=down, root=docs)
    assert sorted(report.errors) == paths and report.indexed_files == 0 and len(asked) == 2


def test_a_path_outside_the_folder_touches_nothing(docs, words, tmp_path, capsys, monkeypatch):
    (docs / "a.md").write_text("gatto")
    (tmp_path / "a.md").write_text("altro")
    assert main([]) == 0
    monkeypatch.chdir(tmp_path)
    for wrong in ("a.md", str(tmp_path / "missing" / "a.md")):
        assert main([wrong]) == 1
        assert "outside" in capsys.readouterr().err
    assert texts(Documents(load_settings(), words).now().retriever, "gatto") == ["gatto"]


def test_the_same_path_twice_and_a_link(docs, words, capsys):
    path = docs / "a.md"
    path.write_text("gatto")
    assert main([str(path), str(docs / "." / "a.md")]) == 0
    assert "1 files indexed" in capsys.readouterr().out
    (docs / "link.md").symlink_to(path)
    assert main([]) == 0 and names() == ["a.md", "link.md"]


def test_a_name_that_is_not_text(docs, words, capsys):
    (docs / "b.md").write_text("gatto")
    with open(str(docs).encode() + b"/a\xff.md", "w") as file:
        file.write("cane")
    assert main([]) == 1
    assert "1 files indexed" in capsys.readouterr().out and names() == ["b.md"]


def test_only_the_owner_reads_the_index_in_a_folder_of_others(docs, words):
    folder = load_settings().index_path
    folder.mkdir(parents=True)
    folder.chmod(0o755)
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    assert all(p.stat().st_mode & 0o077 == 0 for p in folder.iterdir())


def test_an_index_that_cannot_be_reached_is_told(docs, words, monkeypatch):
    def denied(self, *args, **more):
        raise PermissionError(13, "Permission denied")

    documents = Documents(load_settings(), words)
    monkeypatch.setattr(index_module.Path, "read_text", denied)
    assert isinstance(documents.now().problem, IndexUnusable)


KEPT = ["Introduzione importante.", "# Titolo", "- punto uno\n- punto due", "  rientro", "Attenzione: scade domani", "- Luca: 3\n" * 60 + "fine"]


@pytest.mark.parametrize("first", KEPT)
def test_text_between_two_rules_is_not_lost(docs, words, first):
    (docs / "a.md").write_text(f"---\n{first}\n---\nresto")
    assert main([]) == 0
    [found] = DocumentIndex(load_settings().index_path, "words").nearest(words.embed_query("resto"), 1)
    assert first.strip() in found.content and "resto" in found.content


@pytest.mark.parametrize("header", ["title: X\ntags:\n  - a\n- b\n# nota\n", "Date: 2025-03-10", '"date": 2025-03-10', "dc.title: X\ndate: 2025-03-10"])
def test_a_header_is_not_text(docs, words, header):
    (docs / "a.md").write_text(f"---\n{header}\n---\nresto")
    assert main([]) == 0
    index = DocumentIndex(load_settings().index_path, "words")
    assert index.nearest(words.embed_query("resto"), 1)[0].content == "resto"
    assert bool(index.documents()[0].date) is ("2025" in header)


@pytest.mark.parametrize("text", ["---\ntitle: X\ndate: 2025-99-10\nresto", "---\ntitle: X\nuna frase\ndate: 2025-03-10\n---\nresto"])
def test_a_date_that_cannot_be_read_is_never_silent(docs, words, capsys, text):
    (docs / "a.md").write_text(text)
    assert main([]) == 1 and "header" in capsys.readouterr().err


def test_only_what_is_ours_is_deleted(docs, words):
    folder = load_settings().index_path
    for name in ("index-notes", "index-0123456789ab"):
        (folder / name).mkdir(parents=True)
        (folder / name / "mine.txt").write_text("x")
    (docs / "a.md").write_text("gatto")
    killed = DocumentIndex(folder, "words", anew=True)
    killed.close()
    assert main([]) == 0 and main(["--anew"]) == 0 and main([]) == 0
    assert (folder / "index-notes" / "mine.txt").exists() and (folder / "index-0123456789ab" / "mine.txt").exists()
    assert len([p for p in folder.iterdir() if p.is_dir()]) == 3


def test_one_ingest_at_a_time(docs, words, capsys):
    (docs / "a.md").write_text("gatto")
    with index_module.writer(load_settings().index_path):
        assert main([]) == 1
        assert "another program is indexing" in capsys.readouterr().err
    assert main([]) == 0


def test_an_open_program_recovers_after_an_ingest_killed_before_the_marker(docs, words, monkeypatch):
    (docs / "a.md").write_text("lupo grigio")
    assert main([]) == 0
    retriever = Documents(load_settings(), words).now().retriever
    assert texts(retriever, "lupo")
    (docs / "a.md").write_text("volpe rossa")
    with monkeypatch.context() as patch:
        patch.setattr(DocumentIndex, "_mark", lambda self, name: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            main([])
    before = index_module.marker(load_settings().index_path)
    assert main([]) == 0 and index_module.marker(load_settings().index_path) != before
    assert texts(retriever, "volpe") == ["volpe rossa"]


def test_a_rebuild_that_fails_midway_keeps_a_good_index(docs, monkeypatch):
    picky = Picky()
    monkeypatch.setattr(module, "embeddings_from_config", lambda settings: picky)
    for name in "abc":
        (docs / f"{name}.md").write_text(f"testo {name}")
    assert main([]) == 0
    (docs / "b.md").write_text("vietato")
    assert main(["--anew"]) == 1 and names() == ["a.md", "b.md", "c.md"]


def test_a_path_written_in_a_strange_way_names_the_same_file(docs, words):
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    assert main([str(docs / "manca" / ".." / "a.md")]) == 0 and names() == ["a.md"]


def test_a_soft_hyphen_does_not_split_a_word(docs, words):
    (docs / "a.md").write_text("lavo\u00adrare")
    assert main([]) == 0
    assert DocumentIndex(load_settings().index_path, "words").nearest(words.embed_query("lavorare"), 1)[0].content == "lavorare"


def test_one_opening_does_not_make_another_old(docs, words):
    (docs / "a.md").write_text("gatto")
    assert main([]) == 0
    folder = load_settings().index_path
    first = DocumentIndex(folder, "words")
    assert len(first) == 1
    (docs / "a.md").write_text("cane")
    elsewhere()
    second = DocumentIndex(folder, "words")
    for index in (second, first):
        assert index.nearest(words.embed_query("cane"), 1)[0].score > 0.9
