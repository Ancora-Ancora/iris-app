"""The files of the Workspace in the page: listed, downloaded, and under the answer that made them."""

import asyncio
import json
import os
import threading
import time
from urllib.parse import quote, unquote

import pytest
from fastapi.testclient import TestClient

from iris.harness.database import Database
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.kept import kept_in
from iris.live_conversation import LiveConversation
from iris.schemas.context import ContextPolicy
from iris.web import server
from iris.web.server import create_app
from iris.workspace.workspace import Workspace
from tests.fakes import Answering
from tests.modes import a_mode
from tests.test_web_server import assert_forbidden, assert_protected

HERE = "http://localhost:8700"
FILES, STATE, REQUESTS = "/api/files/", "/api/conversation", "/api/requests"
CREATED = ("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": "riepilogo"})
NOT_READ = "Non riesco a leggere la cartella dei file."
PARTLY_READ = "Non riesco a leggere una parte della cartella dei file: qui può mancare qualcosa."


@pytest.fixture
def ws(tmp_path):
    return Workspace.for_user("anna", root=tmp_path / "files")


def opened(workspace, *steps, kept=None, spawn=lambda job: job()):
    """A page on a Conversation with a scripted model that can create documents in `workspace`."""
    live = LiveConversation(
        ScriptedProvider(steps or [answer("Fatto")]), a_mode("You are IRIS."), policy=ContextPolicy(),
        controller=TurnController(), spawn=spawn, kept=kept, workspace=workspace,
    )  # fmt: skip
    if isinstance(spawn, Answering):
        spawn.live = live
    return TestClient(create_app(live, 8700, workspace=workspace), base_url=HERE, headers={"origin": HERE})


@pytest.fixture
def client(ws):
    return opened(ws)


def listed(client):
    response = client.get(STATE)
    assert response.status_code == 200
    return response.json()["files"]


def ask(client):
    body = {"conversation": client.get(STATE).json()["id"], "text": "Un riepilogo", "keep": False}
    return client.post(REQUESTS, json=body).json()["exchanges"][-1]


def put(ws, path, when, data=b"x"):
    ws.create(path, data)
    os.utime(ws.folder / path, (when, when))


# The list


def test_no_files_yet_and_no_folder_made(client, ws, tmp_path):
    assert listed(client) == {"folder": str(ws.folder), "list": [], "more": False, "problem": None}
    assert list(tmp_path.iterdir()) == []


def test_files_listed_the_newest_above(client, ws):
    put(ws, "riepilogo.pdf", 1_000_000_000, b"x" * 24_000)
    put(ws, "relazioni/marzo.docx", 1_100_000_000)
    (ws.folder / ".nascosto").write_bytes(b"x")  # the newest, and hidden
    (ws.folder / "link.pdf").symlink_to(ws.folder / "riepilogo.pdf")
    shown = listed(client)["list"]
    assert [(file["name"], file["path"]) for file in shown] == [("relazioni/marzo.docx",) * 2, ("riepilogo.pdf",) * 2]
    assert shown[0]["text"].startswith("DOCX, 1 byte, martedì 9 novembre 2004, ")
    assert shown[1]["text"].startswith("PDF, 24 KB, domenica 9 settembre 2001, ")


def test_more_than_200(client, ws):
    for number in range(201):
        put(ws, f"{number}.pdf", 1_000_000_000 + number)
    seen = listed(client)
    assert [file["path"] for file in seen["list"]] == [f"{number}.pdf" for number in range(200, 0, -1)]
    assert seen["more"] is True
    (ws.folder / "0.pdf").unlink()
    assert listed(client)["more"] is False


def test_a_name_that_is_not_utf_8_hides_no_other(client, ws):
    ws.create("buono.pdf", b"x")
    with open(os.path.join(os.fsencode(ws.folder), b"caff\xe8.pdf"), "wb"):
        pass
    assert [file["path"] for file in listed(client)["list"]] == ["buono.pdf"]


@pytest.mark.parametrize("name", [b"~bozza.pdf", b"a\\b.pdf", b"caff\xe8.pdf", b"~vecchi/m.pdf"])
def test_files_with_a_name_that_is_refused_are_never_no_files(client, ws, name):
    path = os.path.join(os.fsencode(ws.folder), name)
    os.makedirs(os.path.dirname(path))
    with open(path, "wb"):
        pass
    seen = listed(client)
    assert (seen["list"], seen["problem"]) == ([], PARTLY_READ)


def test_a_workspace_that_cannot_be_read_leaves_the_conversation(client, ws):
    ask(client)
    ws.folder.parent.mkdir(parents=True)
    ws.folder.write_bytes(b"a file, not a folder")
    state = client.get(STATE).json()
    assert state["files"] == {"folder": str(ws.folder), "list": [], "more": False, "problem": NOT_READ}
    assert state["exchanges"][0]["answer"] == "Fatto"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
@pytest.mark.parametrize("closed", [".", "sub"])
def test_files_that_cannot_be_read_are_never_no_files(client, ws, closed):
    """The Workspace that can be opened but not entered shows its subfolders, not what they hold."""
    ws.create("sub/a.pdf", b"x")
    folder = ws.folder / closed
    folder.chmod(0o400)
    try:
        seen = listed(client)
    finally:
        folder.chmod(0o700)
    assert (seen["list"], seen["problem"]) == ([], PARTLY_READ)
    assert [file["path"] for file in listed(client)["list"]] == ["sub/a.pdf"]


def test_whatever_the_listing_meets_leaves_the_conversation(client, monkeypatch):
    def broken(self, most):
        raise OverflowError("out of range")

    ask(client)
    monkeypatch.setattr(Workspace, "files", broken)
    state = client.get(STATE).json()
    assert state["files"]["problem"] == NOT_READ and state["exchanges"][0]["answer"] == "Fatto"


def test_a_fault_of_the_listing_is_logged_once_and_without_its_text(client, monkeypatch, caplog):
    """The page asks for its state again and again."""

    def broken(self, most):
        raise OverflowError("secret text")

    monkeypatch.setattr(Workspace, "files", broken)
    listed(client)
    listed(client)
    assert caplog.messages == ["the files of the workspace could not be listed: OverflowError"]


def test_a_workspace_that_cannot_be_read_is_no_fault(client, ws, caplog):
    """The page says it."""
    ws.folder.parent.mkdir(parents=True)
    ws.folder.write_bytes(b"a file, not a folder")
    assert listed(client)["problem"] == NOT_READ
    assert caplog.messages == []


# The download


def as_served(client, address):
    """Status, headers and body for an address as uvicorn reads it: the test client decodes twice, and
    puts `..` in order as a browser does."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": unquote(address), "raw_path": address.encode(), "query_string": b"", "root_path": "",
        "headers": [(b"host", b"localhost:8700")], "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8700),
    }  # fmt: skip
    asyncio.run(client.app(scope, receive, send))
    headers = {name.decode(): value.decode() for name, value in sent[0]["headers"]}
    return sent[0]["status"], headers, b"".join(message["body"] for message in sent[1:])


def test_downloaded_as_it_is(client, ws):
    data = bytes(range(256)) * 1_000
    ws.create("relazioni/perché €.pdf", data)
    response = client.get(FILES + quote("relazioni/perché €.pdf"))
    assert (response.status_code, response.content) == (200, data)
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["content-disposition"] == "attachment; filename*=utf-8''perch%C3%A9%20%E2%82%AC.pdf"
    assert_protected(response)


@pytest.mark.parametrize("name", ["50%.pdf", "a%2Fb.pdf", "a\nb.pdf", "a.pdf\n", "n#1.pdf", "ma?.pdf", "a+b.pdf", 'a"b;.html'])
def test_names_with_characters_of_an_address(client, ws, name):
    ws.create(name, name.encode())
    status, headers, body = as_served(client, FILES + quote(name, safe=""))
    assert (status, body) == (200, name.encode())
    assert headers["content-type"] == "application/octet-stream"
    assert headers["content-disposition"] == f"attachment; filename*=utf-8''{quote(name)}"


def test_a_link_inside_is_downloaded_with_the_name_asked(client, ws):
    ws.create("vero.pdf", b"x")
    (ws.folder / "link.pdf").symlink_to(ws.folder / "vero.pdf")
    assert client.get(FILES + "link.pdf").headers["content-disposition"] == 'attachment; filename="link.pdf"'


def test_a_hidden_folder_above_the_workspace_hides_nothing(tmp_path):
    ws = Workspace.for_user("anna", root=tmp_path / ".iris" / "files")
    ws.create("vero.pdf", b"x")
    (ws.folder / "link.pdf").symlink_to(ws.folder / "vero.pdf")
    client = opened(ws)
    assert [client.get(FILES + name).content for name in ("vero.pdf", "link.pdf")] == [b"x", b"x"]


def assert_not_there(response):
    assert (response.status_code, response.json()) == (404, {"error": "not_there"})
    assert_protected(response)


@pytest.fixture
def around(ws, tmp_path):
    """A Workspace with something to steal beside it."""
    ws.create("buono.pdf", b"x")
    ws.create("cartella/x.pdf", b"x")
    (ws.folder / ".nascosto").write_bytes(b"x")  # by the person: IRIS writes no hidden file
    (ws.folder / ".cartella").mkdir()
    (ws.folder / ".cartella" / "x.pdf").write_bytes(b"x")
    beside = ws.folder.parent / "allegati"
    beside.mkdir()
    (beside / "foto.png").write_bytes(b"secret")
    (ws.folder / "fuori.png").symlink_to(beside / "foto.png")
    (ws.folder / "fuori").symlink_to(beside)
    (ws.folder / "velato.pdf").symlink_to(ws.folder / ".cartella" / "x.pdf")
    (ws.folder / "velato").symlink_to(ws.folder / ".cartella")
    (ws.folder / "svelato.pdf").symlink_to(ws.folder / ".nascosto")
    return ws


REFUSED = [
    "..%2Fallegati%2Ffoto.png", "%2e%2e/allegati/foto.png", "%2Fetc%2Fpasswd", "/etc/passwd", "fuori.png",
    "fuori/foto.png", ".nascosto", ".cartella/x.pdf", "%2Ecartella%2Fx.pdf", "cartella", "cartella/", "manca.pdf",
    "velato.pdf", "velato/x.pdf", "svelato.pdf",
    "", "%20", ".", "%00", "%0A", "manca%0A.pdf", "buono.pdf%0A", "%FF.pdf", "~", "x" * 5_000,
]  # fmt: skip


@pytest.mark.parametrize("path", REFUSED)
def test_not_found_with_one_answer_for_all(client, around, path):
    assert_not_there(client.get(FILES + path))


@pytest.mark.parametrize("path", [*REFUSED, "../allegati/foto.png", "a/../../allegati/foto.png", "..%252Fallegati%252Ffoto.png"])
def test_not_found_also_for_a_program_that_is_no_browser(client, around, path):
    status, _, body = as_served(client, FILES + path)
    assert (status, json.loads(body)) == (404, {"error": "not_there"})


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a file whatever its mode")
def test_a_file_that_cannot_be_opened_is_not_there(client, around):
    (around.folder / "buono.pdf").chmod(0)
    assert as_served(client, FILES + "buono.pdf") == as_served(client, FILES + "manca.pdf")
    assert_not_there(client.get(FILES + "buono.pdf"))


@pytest.mark.parametrize("instead", [None, "folder"])
def test_a_file_gone_after_the_check_is_not_there(client, around, monkeypatch, instead):
    check = server._file_at

    def checked_then_gone(workspace, path):
        found = check(workspace, path)
        if found is not None:
            found.unlink()
            if instead:
                found.mkdir()
        return found

    missing = as_served(client, FILES + "manca.pdf")
    monkeypatch.setattr(server, "_file_at", checked_then_gone)
    assert as_served(client, FILES + "buono.pdf") == missing


def test_a_part_of_a_file(client, ws):
    ws.create("a.pdf", b"0123456789")
    response = client.get(FILES + "a.pdf", headers={"range": "bytes=2-4"})
    assert (response.status_code, response.content) == (206, b"234")


@pytest.mark.parametrize("path", ["buono.pdf", ""])
def test_nothing_to_download_without_a_workspace(path):
    assert_not_there(opened(None).get(FILES + path))


def test_another_site_gets_no_file(client, around):
    assert_forbidden(client.get(FILES + "buono.pdf", headers={"host": "evil.example:8700"}))
    response = client.get(FILES + "buono.pdf")
    assert response.headers["cross-origin-resource-policy"] == "same-origin"


# Under the answer


def test_the_plan_and_the_files_of_a_request_also_when_opened_again(ws, tmp_path):
    ws.create("appunti.md", b"gas, bolletta")
    path = tmp_path / "iris.sqlite3"
    todos = lambda status: ("write_todos", {"todos": [{"text": "Riordino gli appunti", "status": status}]})
    steps = (
        calls(todos("IN_PROGRESS")),
        calls(("write_file", {"path": "bozza.md", "content": "x"})),
        calls(("edit_file", {"path": "appunti.md", "old": "gas", "new": "luce"})),
        calls(("edit_file", {"path": "appunti.md", "old": "luce", "new": "acqua"})),
        calls(("delete_file", {"path": "bozza.md"})),
        calls(todos("DONE")),
        answer("Fatto."),
    )
    first = opened(ws, *steps, kept=kept_in(Database(path)), spawn=Answering(approve=True))
    exchange = ask(first)
    assert [step["status"] for step in exchange["steps"]] == ["done"] * 6
    assert exchange["documents"] == [{"name": "appunti.md", "path": "appunti.md", "there": True}]
    assert exchange["plan"]["title"] == "Piano, 1 passo su 1 fatto"
    saved = first.get(STATE).json()["id"]
    client = opened(ws, kept=kept_in(Database(path)))
    body = {"conversation": client.get(STATE).json()["id"], "saved": saved}
    [again] = client.post(STATE, json=body).json()["exchanges"]
    assert (again["plan"], again["documents"]) == (exchange["plan"], exchange["documents"])


def test_a_document_under_its_answer(ws):
    client = opened(ws, calls(CREATED), answer("Ecco: riepilogo.pdf"))
    exchange = ask(client)
    assert exchange["documents"] == [{"name": "riepilogo.pdf", "path": "riepilogo.pdf", "there": True}]
    assert exchange["steps"][0]["text"] == "Ha creato il documento riepilogo.pdf"
    [file] = listed(client)["list"]
    assert file["path"] == "riepilogo.pdf" and file["text"].startswith("PDF, ") and ", oggi alle " in file["text"]


def test_a_name_taken_shows_nothing_under_the_answer(ws):
    ws.create("riepilogo.pdf", b"x")
    # Replacing asks: the answer is no.
    exchange = ask(opened(ws, calls(CREATED), answer("No."), spawn=Answering(approve=False)))
    assert exchange["documents"] == []
    assert [step["status"] for step in exchange["steps"]] == ["denied"]
    assert (ws.folder / "riepilogo.pdf").read_bytes() == b"x"


def test_deleted_since_and_opened_again(ws, tmp_path):
    path = tmp_path / "iris.sqlite3"
    first = opened(ws, calls(CREATED), answer("Ecco."), kept=kept_in(Database(path)))
    ask(first)
    saved = first.get(STATE).json()["id"]

    def again():
        client = opened(ws, kept=kept_in(Database(path)))
        body = {"conversation": client.get(STATE).json()["id"], "saved": saved}
        return client.post(STATE, json=body).json()["exchanges"][0]["documents"]

    assert again() == [{"name": "riepilogo.pdf", "path": "riepilogo.pdf", "there": True}]
    (ws.folder / "riepilogo.pdf").unlink()
    assert again() == [{"name": "riepilogo.pdf", "path": "riepilogo.pdf", "there": False}]


# The question for a file, and what comes of the answer

WAIT = 5  # seconds: the most a test waits for the Run
REPLACE = ("write_file", {"path": "appunti.md", "content": "pagare la bolletta"})
DELETE = ("delete_file", {"path": "appunti.md"})
REDRAW = ("crea_documento", {"markdown": "# Nuovo", "formato": "pdf", "nome": "riepilogo"})
CHANGED_SINCE = "È cambiato dopo che te l'ho mostrato."


def asking(workspace, *calls_):
    """A page with a call on a file waiting; what ends its Run follows."""
    threads = []

    def spawn(job):
        threads.append(threading.Thread(target=job, daemon=True))
        threads[-1].start()

    client = opened(workspace, *[calls(one) for one in calls_], answer("Fatto."), spawn=spawn)
    ask(client)

    def waiting():
        deadline = time.monotonic() + WAIT
        while (state := client.get(STATE).json())["pending"] is None:
            assert time.monotonic() < deadline, "nothing was asked"
            time.sleep(0.001)
        return state

    def decided(approve):
        state = waiting()
        body = {"conversation": state["id"], "number": state["pending"]["number"], "approve": approve}
        assert client.post("/api/decisions", json=body).status_code == 200
        threads[0].join(WAIT)
        return client.get(STATE).json()["exchanges"][-1]["asked"][0]

    return client, waiting, decided


@pytest.mark.parametrize(
    ("proposed", "approve", "title", "content"),
    [
        (REPLACE, True, "File sostituito", b"pagare la bolletta"),
        (REPLACE, False, "File non toccato", b"vecchio"),
        (DELETE, True, "File cancellato", None),
        (DELETE, False, "File non toccato", b"vecchio"),
    ],
)
def test_the_answer_to_the_question_of_a_file(ws, proposed, approve, title, content):
    ws.create("appunti.md", b"vecchio")
    client, waiting, decided = asking(ws, proposed)
    assert waiting()["exchanges"][0]["asked"][0]["file"] == {"path": "appunti.md", "name": "appunti.md", "there": True}
    assert (ws.folder / "appunti.md").read_bytes() == b"vecchio"
    assert decided(approve)["title"] == title
    left = ws.folder / "appunti.md"
    assert (left.read_bytes() if left.exists() else None) == content


def test_a_look_at_the_file_leaves_the_question_waiting(ws):
    ws.create("appunti.md", b"vecchio")
    client, waiting, decided = asking(ws, REPLACE)
    before = waiting()["pending"]
    assert client.get(FILES + "appunti.md").content == b"vecchio"
    assert waiting()["pending"] == before
    (ws.folder / "appunti.md").unlink()
    assert waiting()["exchanges"][0]["asked"][0]["file"] == {"path": "appunti.md", "name": "appunti.md", "there": False}
    decided(False)


@pytest.mark.parametrize(
    ("name", "proposed"), [("appunti.md", REPLACE), ("appunti.md", DELETE), ("riepilogo.pdf", REDRAW)]
)
def test_a_file_changed_while_asked_is_left_and_said_so(ws, name, proposed):
    ws.create(name, b"vecchio")
    _, waiting, decided = asking(ws, proposed)
    waiting()
    (ws.folder / name).write_bytes(b"cambiato a mano")
    outcome = decided(True)
    assert (outcome["title"], outcome["why"], outcome["details"]) == ("File non toccato", CHANGED_SINCE, None)
    assert (ws.folder / name).read_bytes() == b"cambiato a mano"


def test_a_new_conversation_leaves_the_file_asked_about(ws):
    ws.create("appunti.md", b"vecchio")
    client, waiting, _ = asking(ws, DELETE)
    old = waiting()
    assert old["pending"]["leaving"] == "Il file appunti.md resterà com'è."
    new = client.post(STATE, json={"conversation": old["id"]}).json()
    assert new["pending"] is None and new["exchanges"] == []
    assert (ws.folder / "appunti.md").read_bytes() == b"vecchio"
