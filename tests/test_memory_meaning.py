"""Recall by meaning, and by words where there is no vector to compare. No network."""

import sqlite3
import threading
from types import SimpleNamespace

import openai
import pytest

from iris.config import load_settings
from iris.harness.database import Database
from iris.harness.memory import MIN_SIMILARITY, MemoryStore
from iris.kept import open_kept
from iris.providers.openai_embeddings import OpenAIEmbeddings
from iris.rag.embeddings import EmbeddingError
from iris.rag.scripted import WordEmbeddings
from iris.schemas.memory import MemoryEntry

ALIKE = {"vivo": "casa", "abita": "casa", "città": "luogo", "valencia": "luogo"}


def entry(content):
    return MemoryEntry(content=content, kind="detail", source="test")


def contents(found):
    return [e.content for e in found]


@pytest.fixture
def words():
    return WordEmbeddings(ALIKE)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "memory.sqlite3"


def test_found_without_a_word_in_common(words):
    memory = MemoryStore(Database(), embeddings=words)
    memory.remember(entry("L'utente abita a Valencia"))
    [found] = memory.recall("città in cui vivo")
    assert found.content == "L'utente abita a Valencia" and MIN_SIMILARITY < found.relevance < 1
    assert MemoryStore(Database()).recall("città in cui vivo") == []


def test_below_the_threshold_nothing_even_if_alone_and_with_a_word_in_common(words):
    memory = MemoryStore(Database(), embeddings=words)
    memory.remember(entry("gatto uno due tre quattro cinque sei sette otto nove dieci undici dodici"))
    assert memory.recall("gatto") == []


def test_most_similar_first_then_the_limit(words):
    memory = MemoryStore(Database(), embeddings=words)
    for content in ("gatto nero grande", "gatto", "gatto nero"):
        memory.remember(entry(content))
    assert contents(memory.recall("gatto", 2)) == ["gatto", "gatto nero"]


def test_a_vector_of_another_model_is_never_compared(path, words):
    MemoryStore(Database(path), embeddings=words).remember(entry("L'utente abita a Valencia"))
    other = WordEmbeddings(ALIKE)
    other.name = "other"
    memory = MemoryStore(Database(path), embeddings=other)
    assert contents(memory.recall("Valencia")) == ["L'utente abita a Valencia"]
    assert memory.recall("città in cui vivo") == []
    assert other.asked == []  # nothing to compare: nothing is asked


def test_each_memory_compared_as_it_can(path, words):
    MemoryStore(Database(path)).remember(entry("La città preferita è Roma"))
    memory = MemoryStore(Database(path), embeddings=words)
    memory.remember(entry("abita a Valencia"))
    assert set(contents(memory.recall("città in cui vivo"))) == {"La città preferita è Roma", "abita a Valencia"}


def test_kept_when_the_embeddings_fail(words):
    memory = MemoryStore(Database(), embeddings=WordEmbeddings(fails=True))
    ref = memory.remember(entry("visita dal dentista"))
    assert [e.id for e in memory.recall("dentista")] == [ref]


def test_found_by_words_when_the_embeddings_fail_later(words):
    memory = MemoryStore(Database(), embeddings=words)
    memory.remember(entry("visita dal dentista"))
    words.fails = True
    assert contents(memory.recall("dentista")) == ["visita dal dentista"]


def test_another_error_of_the_embeddings_is_not_hidden():
    broken = SimpleNamespace(name="x", embed_documents=lambda texts: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        MemoryStore(Database(), embeddings=broken).remember(entry("uno"))


@pytest.mark.parametrize("vector", [[], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0], ["a"]])
def test_a_vector_that_says_nothing_is_not_kept(vector):
    odd = SimpleNamespace(name="x", embed_documents=lambda texts: [vector], embed_query=lambda text: [1.0, 0.0])
    memory = MemoryStore(Database(), embeddings=odd)
    memory.remember(entry("dentista"))
    assert contents(memory.recall("dentista")) == ["dentista"]


def test_a_query_whose_vector_says_nothing_compares_by_words(words):
    memory = MemoryStore(Database(), embeddings=words)
    memory.remember(entry("dentista"))
    words.embed_query = lambda text: [0.0] * 512
    assert contents(memory.recall("dentista")) == ["dentista"]


def test_a_vector_of_another_length_is_compared_by_words(words):
    memory = MemoryStore(Database(), embeddings=words)
    memory.remember(entry("dentista"))
    words.embed_query = lambda text: [1.0, 0.0]
    assert contents(memory.recall("dentista")) == ["dentista"]


def test_owners_apart(path, words):
    a = MemoryStore(Database(path), "a", embeddings=words)
    a.remember(entry("L'utente abita a Valencia"))
    b = a.for_user("b")
    assert b.recall("città in cui vivo") == []
    b.remember(entry("abita a Valencia"))  # the view of B has the embeddings too
    assert contents(b.recall("città in cui vivo")) == ["abita a Valencia"]


def test_the_file_is_free_while_the_service_is_asked(path):
    asked, go = threading.Event(), threading.Event()

    class Slow(WordEmbeddings):
        def embed_documents(self, texts):
            asked.set()
            assert go.wait(5)
            return super().embed_documents(texts)

    slow = MemoryStore(Database(path), embeddings=Slow())
    thread = threading.Thread(target=slow.remember, args=(entry("lento"),))
    thread.start()
    try:
        assert asked.wait(5)
        other = MemoryStore(Database(path))
        other.remember(entry("svelto"))
        assert contents(other.all()) == ["svelto"] == contents(slow.all())
    finally:
        go.set()
        thread.join(5)
    assert contents(slow.all()) == ["lento", "svelto"]


def test_a_file_made_before_the_vectors(path):
    MemoryStore(Database(path)).remember(entry("dentista"))
    with sqlite3.connect(path) as raw:
        raw.execute("DROP TABLE memory_vectors")
    memory = MemoryStore(Database(path), embeddings=WordEmbeddings())
    assert contents(memory.recall("dentista")) == ["dentista"]


def test_the_vector_is_beside_the_memory_with_its_model_and_owner(path, words):
    ref = MemoryStore(Database(path), "a", embeddings=words).remember(entry("dentista"))
    with sqlite3.connect(path) as raw:
        assert raw.execute("SELECT memory_id, user_id, model FROM memory_vectors").fetchall() == [(ref, "a", "words")]
        assert raw.execute("SELECT content FROM memories").fetchall() == [("dentista",)]


# the commands


@pytest.fixture
def service(monkeypatch):
    """The SDK of OpenAI, without network."""
    seen = SimpleNamespace(options=[], models=[], error=None)

    def create(model, input, **_):
        seen.models.append(model)
        if seen.error:
            raise seen.error
        vectors = WordEmbeddings(ALIKE).embed_documents(input)
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vectors)])

    def client(**options):
        seen.options.append(options)
        return SimpleNamespace(embeddings=SimpleNamespace(create=create))

    monkeypatch.setattr(openai, "OpenAI", client)
    return seen


def test_the_commands_use_the_model_of_the_documents(monkeypatch, service):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("IRIS_EMBEDDING_MODEL", "m-2")
    memory = open_kept(load_settings()).memory
    memory.remember(entry("abita a Valencia"))
    assert contents(memory.recall("città in cui vivo")) == ["abita a Valencia"]
    assert set(service.models) == {"m-2"}
    [options] = service.options
    assert options["timeout"] <= 10 and options["max_retries"] == 0


def test_a_failure_of_the_service_does_not_lose_the_memory(monkeypatch, service):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    service.error = openai.OpenAIError("down")
    memory = open_kept(load_settings()).memory
    memory.remember(entry("dentista"))
    assert contents(memory.recall("dentista")) == ["dentista"]


def test_without_a_key_by_words_and_nothing_is_asked(service):
    memory = open_kept(load_settings()).memory
    memory.remember(entry("dentista"))
    assert contents(memory.recall("dentista")) == ["dentista"] and service.options == []


def test_the_documents_keep_their_patience(monkeypatch, service):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    OpenAIEmbeddings(load_settings())
    assert service.options == [{"api_key": "k", "max_retries": 2, "timeout": 60}]
    with pytest.raises(EmbeddingError):
        service.error = openai.OpenAIError("down")
        OpenAIEmbeddings(load_settings()).embed_query("x")


@pytest.mark.parametrize("query", ["?!", "…"])
def test_a_query_without_a_word_finds_nothing(words, query):
    memory = MemoryStore(Database(), embeddings=SimpleNamespace(
        name="x", embed_documents=lambda texts: [[1.0]], embed_query=lambda text: [1.0]))  # fmt: skip
    memory.remember(entry("dentista"))
    assert memory.recall("dentista") and memory.recall(query) == []


def test_a_damaged_vector_does_not_hide_its_memory(path):
    odd = SimpleNamespace(name="x", embed_documents=lambda texts: [[1.0]], embed_query=lambda text: [1.0])
    memory = MemoryStore(Database(path), embeddings=odd)
    memory.remember(entry("dentista"))
    with sqlite3.connect(path) as raw:
        raw.execute("UPDATE memory_vectors SET vector = ?", (b"\x00\x00\xc0\x7f",))  # not a number
    assert contents(memory.recall("dentista")) == ["dentista"]


@pytest.mark.parametrize(
    "answer", ["<html>", SimpleNamespace(data=None), SimpleNamespace(), None, ValueError("secret"), UnicodeEncodeError("ascii", "x", 0, 1, "secret"),
               SimpleNamespace(data=[SimpleNamespace(index=None, embedding=None)])],
)  # fmt: skip
def test_an_answer_that_is_not_a_vector_does_not_lose_the_memory(monkeypatch, answer):
    def create(**_):
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    embeddings = OpenAIEmbeddings(load_settings(), client)
    if not isinstance(answer, SimpleNamespace) or not getattr(answer, "data", None):
        with pytest.raises(EmbeddingError) as error:
            embeddings.embed_query("x")
        assert "secret" not in str(error.value)
    memory = MemoryStore(Database(), embeddings=embeddings)
    memory.remember(entry("dentista"))
    assert contents(memory.recall("dentista")) == ["dentista"]
