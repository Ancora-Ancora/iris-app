"""Files attached in the page: sent to the server, refused, and shown in the Conversation."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from iris import demo_pagina as demo
from iris.files import LARGEST, Files
from iris.harness.database import Database
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.live_conversation import LiveConversation
from iris.schemas.context import ContextPolicy
from iris.web.server import create_app
from tests.draw_fixtures import MEDIA
from tests.fakes import Answering
from tests.modes import a_mode

HERE = "http://localhost:8700"
UPLOAD, REQUESTS, STATE = "/api/attachments", "/api/requests", "/api/conversation"
NOTES, SCAN, PLAIN = ((MEDIA / name).read_bytes() for name in ("appunti.png", "scansione.pdf", "lineare.pdf"))


class Page:
    """A page on a Conversation with a scripted model and the files of `folder`."""

    def __init__(self, folder, *steps, kept=None, files=True, origin=HERE):
        self.folder = folder
        self.provider = ScriptedProvider(steps or [answer("Vedo.")])
        found = Files(folder, "anna") if files else None
        self.live = LiveConversation(
            self.provider, a_mode("You are IRIS."), policy=ContextPolicy(), controller=TurnController(),
            spawn=lambda job: job(), files=found, kept=kept,
        )  # fmt: skip
        self.app = create_app(self.live, 8700, found)
        self.client = TestClient(self.app, base_url=HERE, headers={"origin": origin})

    def upload(self, name, data):
        return self.client.post(UPLOAD, params={"name": name}, content=data)

    def ask(self, text="Cosa vedi?", **more):
        body = {"conversation": self.live.state().id, "text": text, "keep": False, **more}
        return self.client.post(REQUESTS, json=body)

    def kept(self):
        return sorted(p.name for p in self.folder.rglob("*") if p.is_file())


@pytest.fixture
def page(tmp_path):
    return Page(tmp_path / "files")


def refused(response):
    return response.status_code, response.json()["error"]


def test_a_file_is_kept_then_named_in_the_request(page):
    sent = page.upload("appunti è #1.png", NOTES)
    assert (sent.status_code, sent.json()) == (200, {"name": "appunti è #1.png"})
    [exchange] = page.ask(attachments=["appunti è #1.png"]).json()["exchanges"]
    assert exchange["attachments"] == ["appunti è #1.png"] and exchange["request"] == "Cosa vedi?"
    content = page.provider.requests[0][0][-1]["content"]
    assert [p["type"] for p in content] == ["text", "text", "image"]


def test_a_request_without_attachments_is_as_before(page):
    [exchange] = page.ask().json()["exchanges"]
    assert exchange["attachments"] == [] and isinstance(page.provider.requests[0][0][-1]["content"], str)


@pytest.mark.parametrize("name, data", [("a.png", b"ciao"), ("a.pdf", b"%PDF-1.4 rotto"), ("a.png", b"")])
def test_a_file_that_is_not_one_of_the_four_types(page, name, data):
    assert refused(page.upload(name, data)) == (422, "attachment_type") and page.kept() == []


def test_a_file_too_large_is_cut_off_while_it_arrives(page):
    given = []

    def pieces():
        for _ in range(100):
            given.append(1)
            yield b"\x89PNG\r\n\x1a\n" + b"x" * 999_992

    assert refused(page.client.post(UPLOAD, params={"name": "a.png"}, content=pieces())) == (413, "attachment_size")
    assert refused(page.upload("a.png", bytes(LARGEST + 1))) == (413, "attachment_size")
    assert page.kept() == []


def raw(app, messages, headers=()):
    """What the server says to a request whose body arrives as `messages`, and how many it took."""
    taken, sent = [], []

    async def receive():
        taken.append(1)
        return messages[len(taken) - 1]

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": UPLOAD, "raw_path": UPLOAD.encode(), "query_string": b"name=a.png", "root_path": "",
        "headers": [(b"host", b"localhost:8700"), (b"origin", HERE.encode()), *headers],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8700),
    }  # fmt: skip
    asyncio.run(app(scope, receive, send))
    return sent[0]["status"], len(taken)


def test_the_rest_of_a_file_too_large_is_never_read(page):
    piece = {"type": "http.request", "body": bytes(8_000_000), "more_body": True}
    assert raw(page.app, [piece] * 9) == (413, 3)
    assert raw(page.app, [piece] * 9, [(b"content-length", b"20000001")]) == (413, 0)


def test_a_page_closed_while_it_sends_leaves_nothing(page):
    piece = {"type": "http.request", "body": NOTES, "more_body": True}
    status, _ = raw(page.app, [piece, {"type": "http.disconnect"}])
    assert status < 500 and page.kept() == []


def test_a_request_with_five_files_or_one_not_there(page):
    names = [page.upload("a.png", NOTES).json()["name"]]
    before = page.live.state()
    assert refused(page.ask(attachments=["1", "2", "3", "4", "5"])) == (422, "attachment_count")
    for wrong in ("manca.png", "../a.png", "/etc/passwd", ""):
        assert refused(page.ask(attachments=[*names, wrong])) == (422, "attachment_missing")
    assert page.ask(attachments="a.png").status_code == 422
    assert page.live.state() == before and page.provider.requests == []


def test_the_same_file_named_twice_is_sent_once(page):
    [exchange] = page.ask(attachments=[page.upload("a.png", NOTES).json()["name"]] * 2).json()["exchanges"]
    assert exchange["attachments"] == ["a.png"]


def test_another_site_can_send_nothing(tmp_path):
    page = Page(tmp_path / "files", origin="http://example.com")
    assert page.upload("a.png", NOTES).status_code == 403 and page.kept() == []


def test_a_disk_that_cannot_be_written(page, monkeypatch):
    def full(self, name, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Files, "attach", full)
    assert refused(page.upload("a.png", NOTES)) == (503, "attachment_failed")


def test_a_page_without_files(tmp_path):
    page = Page(tmp_path / "files", files=False)
    assert refused(page.upload("a.png", NOTES)) == (422, "attachment_missing")


def test_a_saved_conversation_shows_the_names(tmp_path):
    kept = kept_in(Database())
    page = Page(tmp_path / "files", kept=kept)
    page.ask(attachments=[page.upload("appunti.png", NOTES).json()["name"]])
    saved = page.live.state().id
    again = Page(tmp_path / "files", kept=kept)
    body = {"conversation": again.live.state().id, "saved": saved}
    [exchange] = again.client.post(STATE, json=body).json()["exchanges"]
    assert exchange["attachments"] == ["appunti.png"]


def read(path, **more):
    return calls(("read_document", {"path": path, **more}))


def test_the_source_says_the_page_and_that_it_was_seen(tmp_path):
    transcribed = [answer(text) for text in ("Uno", "Il percorso è di 115 km", "Tre")]
    said = answer("Sono «115 km» [scansione.pdf#p2].")
    page = Page(tmp_path / "files", read("allegati/scansione.pdf"), *transcribed, said)
    [exchange] = page.ask(attachments=[page.upload("scansione.pdf", SCAN).json()["name"]]).json()["exchanges"]
    assert exchange["sources"] == [
        {
            "title": "scansione.pdf, pagina 2, data non indicata, letta da un'immagine",
            "quoted": "115 km", "holds": True, "columns": None,
        }  # fmt: skip
    ]
    [step] = exchange["steps"]
    assert (step["text"], step["detail"]) == ("Ha letto scansione.pdf", "3 pagine, guardate come immagini")


def test_the_steps_of_a_reading(tmp_path):
    page = Page(tmp_path / "files", read("allegati/lineare.pdf", pages=[1]), read("manca.pdf"), answer("Ecco."))
    [exchange] = page.ask(attachments=[page.upload("lineare.pdf", PLAIN).json()["name"]]).json()["exchanges"]
    assert [(s["status"], s["text"]) for s in exchange["steps"]] == [
        ("done", "Ha letto lineare.pdf"), ("failed", "Lettura di manca.pdf non riuscita"),
    ]  # fmt: skip
    assert exchange["steps"][0]["detail"] == "1 pagina"


# The demo


@pytest.fixture
def client(tmp_path):
    files = demo.DemoFiles(tmp_path, "local")
    with demo.demo_documents() as documents:
        spawn = Answering()
        spawn.live = demo.demo_live(pause=0, documents=documents, spawn=spawn, files=files)
        yield TestClient(create_app(spawn.live, 8700, files), base_url=HERE, headers={"origin": HERE})
        spawn.live.close()


def demo_ask(client, text, *names):
    attached = [client.post(UPLOAD, params={"name": n}, content=(MEDIA / n).read_bytes()).json()["name"] for n in names]
    body = {"conversation": client.get(STATE).json()["id"], "text": text, "keep": False, "attachments": attached}
    return client.post(REQUESTS, json=body).json()["exchanges"][-1]


def test_the_demo_answers_on_images_and_pdfs(client):
    seen = demo_ask(client, "Cosa vedi?", "appunti.png")
    assert seen["answer"].startswith("Ho ricevuto appunti.png.") and seen["steps"] == [] and seen["stopped"] is None
    both = demo_ask(client, "E questi?", "appunti.png", "lineare.pdf")
    assert [s["text"] for s in both["steps"]] == ["Ha letto lineare.pdf"]
    read_now = demo_ask(client, "E qui?", "scansione.pdf")
    assert read_now["steps"][0]["text"] == "Ha letto scansione.pdf"
    assert read_now["sources"][0]["holds"] and "pagina 1" in read_now["sources"][0]["title"]
    assert demo_ask(client, demo.REQUESTS[1])["answer"].startswith("Ho impostato")


def test_the_demo_still_summarises_and_never_restarts(client):
    shown = [demo_ask(client, text) for text in (*demo.REQUESTS, demo.MEMORY_REQUEST, demo.KNOWLEDGE_REQUEST) * 2]
    notices = {e["notice"] for e in shown}
    assert any(n and "riassunti" in n for n in notices) and not any(n and "ricominciato" in n for n in notices)


def test_an_image_in_the_demo_takes_little_room(tmp_path):
    from PIL import Image

    Image.effect_noise((3000, 2000), 90).save(tmp_path / "foto.png")
    files = demo.DemoFiles(tmp_path / "files", "local")
    copy = files.image(files.attach_file(str(tmp_path / "foto.png")))
    assert max(copy.width, copy.height) == 512
    assert json.dumps(files.content("Ciao", ["foto.png"])[2].payload["width"]) == "512"
