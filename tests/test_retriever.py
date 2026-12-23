"""Search by meaning: how many, in which order, above what, since when."""

from datetime import date

import pytest

from iris.rag.index import DocumentIndex
from iris.rag.ingest import ingest
from iris.rag.retriever import EmbeddingMismatch, Retriever, document_recall, document_reciprocal_rank
from iris.schemas.knowledge import Chunk
from iris.rag.scripted import WordEmbeddings


@pytest.fixture
def search(tmp_path):
    """Index these documents (name, text, date) and give the search on them."""

    def made(*documents, alike=None, min_score=0.3):
        paths = []
        for name, text, day in documents:
            path = tmp_path / name
            path.write_text(f"---\ndate: {day}\n---\n{text}" if day else text)
            paths.append(str(path))
        words = WordEmbeddings(alike)
        index = DocumentIndex(tmp_path / "index", "words")
        assert ingest(paths, index=index, embeddings=words, root=tmp_path).errors == {}
        return Retriever(index, words, min_score).search

    return made


GATTI = [(f"{i}.md", "gatto " * i + "cane", f"2025-01-0{i}") for i in range(1, 8)]


@pytest.mark.parametrize("k", [1, 3, 5])
def test_at_most_k_the_most_similar_first(search, k):
    found = search(*GATTI)("gatto", k)
    assert [c.source_ref for c in found] == [f"{i}.md" for i in range(7, 7 - k, -1)]
    assert all(0 < c.score <= 1.000001 for c in found) and found == sorted(found, key=lambda c: -c.score)


def test_five_unless_said(search):
    assert len(search(*GATTI)("gatto")) == 5


def test_a_segment_below_the_threshold_is_not_given_though_alone(search):
    only = ("a.md", "uno due tre quattro cinque sei sette otto nove dieci undici dodici", None)
    assert search(only)("uno altro") == []
    assert len(search(only, min_score=0.1)("uno altro")) == 1


def test_found_by_meaning_without_a_word_in_common(search):
    found = search(("a.md", "abitazione Valencia", None), alike={"casa": "abitazione"})("casa")
    assert [c.content for c in found] == ["abitazione Valencia"]


def test_an_index_of_another_model(tmp_path):
    index = DocumentIndex(tmp_path / "i", "words")
    other = WordEmbeddings()
    other.name = "other"
    with pytest.raises(EmbeddingMismatch):
        Retriever(index, other)


VERSIONS = [("2023.md", "lavoro agile due giorni", "2023-02-01"), ("2025.md", "lavoro agile tre giorni", "2025-03-10"), ("x.md", "lavoro agile", None)]


def test_after_leaves_out_what_is_older_or_undated(search):
    find = search(*VERSIONS)
    assert {c.source_ref for c in find("lavoro agile giorni")} == {"2023.md", "2025.md", "x.md"}
    assert [(c.source_ref, c.date) for c in find("lavoro agile giorni", after=date(2024, 1, 1))] == [("2025.md", date(2025, 3, 10))]
    assert [c.source_ref for c in find("lavoro agile giorni", after=date(2025, 3, 10))] == ["2025.md"]
    assert find("lavoro agile giorni", after=date(2025, 3, 11)) == []


def test_after_does_not_use_up_the_limit(search):
    newest = [(f"n{i}.md", "gatto cane", "2025-06-01") for i in range(3)]
    assert len(search(*GATTI, *newest)("gatto", 3, date(2025, 6, 1))) == 3


def test_nothing_indexed(tmp_path):
    words = WordEmbeddings()
    assert Retriever(DocumentIndex(tmp_path / "i", "words"), words).search("x") == [] and words.asked == []


def test_a_segment_of_the_right_document_counts_though_it_lacks_the_answer():
    found = [Chunk("b#0", "altro", "b.md", 0), Chunk("a#4", "premessa, senza la risposta", "a.md", 4)]
    assert document_recall(found, ["a.md"]) == 1.0 and document_reciprocal_rank(found, ["a.md"]) == 0.5
    assert document_recall(found, ["a.md", "c.md"]) == 0.5 and document_reciprocal_rank(found, ["c.md"]) == 0
    assert "not of passages" in document_recall.__doc__
