"""The view of the documents and the sources under an answer, as the page is told them."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from iris import demo_conoscenza
from iris import demo_pagina as demo
from iris.config import ConfigError
from iris.live_conversation import Known
from iris.rag.documents import Indexed
from iris.rag.index import EmbeddingMismatch, IndexedDocument, IndexUnusable
from iris.schemas.memory import UserProfile
from iris.web.server import create_app
from iris.web.view import page
from tests.fakes import Answering

HERE = "http://localhost:8700"


@pytest.fixture
def client():
    with demo.demo_documents() as documents:
        spawn = Answering()
        spawn.live = demo.demo_live(pause=0, documents=documents, spawn=spawn)
        yield TestClient(create_app(spawn.live, 8700), base_url=HERE, headers={"origin": HERE})
        spawn.live.close()


def ask(client, text):
    name = client.get("/api/conversation").json()["id"]
    assert client.post("/api/requests", json={"conversation": name, "text": text, "keep": False}).status_code < 300
    return client.get("/api/conversation").json()


def test_the_documents_with_their_dates(client):
    seen = client.get("/api/conversation").json()["knowledge"]
    assert seen["problem"] is None
    assert [(d["title"], d["text"], d["exchange"]) for d in seen["documents"]] == [
        ("lavoro-da-casa-prima.md", "1 febbraio 2023, 1 segmento", None),
        ("lavoro-da-casa.md", "10 marzo 2025, 1 segmento", None),
        ("note/mensa.md", "data non indicata, 1 segmento", None),
        ("scheda.md", "12 maggio 2025, 1 segmento", None),
    ]


def test_sources_one_holds_and_one_does_not(client):
    [exchange] = ask(client, demo.KNOWLEDGE_REQUEST)["exchanges"]
    assert exchange["sources"] == [
        {"title": "lavoro-da-casa.md, 10 marzo 2025", "quoted": "Da casa si può lavorare tre giorni a settimana", "holds": True, "columns": None},
        {"title": "Citazione non verificata", "quoted": "mai di venerdì", "holds": False, "columns": None},
    ]  # fmt: skip
    [step] = exchange["steps"]
    assert step["text"] == "Ha cercato «quanti giorni si può lavorare da casa» nei documenti"
    assert step["detail"].splitlines()[0] == "lavoro-da-casa.md"


def test_sources_of_a_table_a_row_a_sentence_and_one_that_does_not_hold(client):
    [exchange] = ask(client, demo.TABLE_REQUEST)["exchanges"]
    [step] = exchange["steps"]
    assert "scheda.md" in step["detail"].splitlines()
    assert [(s["title"], s["quoted"], s["columns"]) for s in exchange["sources"]] == [
        ("scheda.md, 12 maggio 2025", "| Tour | 95 km | 115 km |", "Colonne: Modalità, VB-10, VB-10 X"),
        ("scheda.md, 12 maggio 2025", "La batteria si ricarica in quattro ore", None),
        ("Citazione non verificata", "si ricarica anche in discesa", None),
    ]


def test_an_answer_without_citations_has_no_sources(client):
    assert ask(client, demo.REQUESTS[1])["exchanges"][0]["sources"] == []


def test_the_demo_with_documents_still_summarises_and_never_restarts(client):
    for request in (*demo.REQUESTS, demo.MEMORY_REQUEST, demo.KNOWLEDGE_REQUEST, demo.TABLE_REQUEST) * 2:
        shown = ask(client, request)
    notices = {e["notice"] for e in shown["exchanges"]}
    assert any(n and "riassunti" in n for n in notices) and not any(n and "ricominciato" in n for n in notices)


@pytest.mark.parametrize("problem,word", [
    (EmbeddingMismatch("a", "b"), "indicizzati di nuovo"), (ConfigError("x"), "chiave di OpenAI"), (IndexUnusable("x"), "Non riesco"),
])  # fmt: skip
def test_an_index_that_cannot_be_used_is_told_and_nothing_else_changes(client, problem, word):
    state = demo.demo_live(pause=0).state()
    documents = (IndexedDocument("a.md", date(2025, 1, 1), 1200),)
    known = Known(UserProfile(user_id="x"), indexed=Indexed(documents, problem=problem))
    shown, plain = page(state, known), page(state, Known(UserProfile(user_id="x")))
    assert word in shown["knowledge"]["problem"] and shown["knowledge"]["documents"][0]["text"] == "1 gennaio 2025, 1.200 segmenti"
    assert plain["knowledge"] == {"documents": [], "problem": None}
    assert {k: v for k, v in shown.items() if k != "knowledge"} == {k: v for k, v in plain.items() if k != "knowledge"}


def test_demo_conoscenza(capsys, monkeypatch):
    import socket

    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network"))
    assert demo_conoscenza.main([]) == 0
    out = capsys.readouterr().out
    assert "[source: mensa.md, no date" in out and "[citation not verified: chiusa la domenica]" in out
    assert "no citations" in out and out.count("casa-2023.md#0, 2023-02-01") == 1 and out.count("casa-2025.md#0, 2025-03-10") == 2
    assert demo_conoscenza.main(["assente"]) == 0 and "versions" not in capsys.readouterr().out
