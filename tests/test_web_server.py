import asyncio
import json
import threading
import time

import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from iris.config import ConfigError, load_settings
from iris.harness.database import DatabaseError
from iris.harness.gateway import ProviderError
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.live_conversation import LiveConversation, Unsaved
from iris.schemas.context import ContextPolicy
from iris.web import server
from iris.web.server import create_app
from iris.web.view import page
from iris.workspace.workspace import Workspace
from tests.modes import a_mode, own_folders, write_mode

WAIT = 5  # seconds: the most a test with a real thread waits for an event
HERE = "http://localhost:8700"
STATE, REQUESTS, RESTART = "/api/conversation", "/api/requests", "/api/conversation"
MODE = "/api/mode"
STYLE = "/static/style.css"
SECRET = "Ricetta del risotto"
HEADERS = {
    "content-security-policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
        "img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "cache-control": "no-store",
    "cross-origin-resource-policy": "same-origin",
}


def open_live(provider=None, *, spawn=lambda job: job()) -> LiveConversation:
    return LiveConversation(
        provider or ScriptedProvider([answer("Fatto")]),
        a_mode("You are IRIS."),
        policy=ContextPolicy(),
        controller=TurnController(),
        spawn=spawn,
    )


def browser(live: LiveConversation, *, origin: str | None = HERE, settings=None, **options) -> TestClient:
    """A browser on the page of `live`; its requests declare `origin`."""
    headers = {} if origin is None else {"origin": origin}
    return TestClient(create_app(live, 8700, settings=settings), base_url=HERE, headers=headers, **options)


def request_body(live: LiveConversation, text: str = "Ciao", keep: bool = False) -> dict:
    return {"conversation": live.state().id, "text": text, "keep": keep}


def assert_protected(response) -> None:
    for name, value in HEADERS.items():
        assert response.headers.get_list(name) == [value]
    assert "access-control-allow-origin" not in response.headers


def assert_forbidden(response) -> None:
    assert (response.status_code, response.content) == (403, b"")
    assert_protected(response)


@pytest.fixture
def live() -> LiveConversation:
    return open_live()


@pytest.fixture
def asked(live) -> LiveConversation:
    """A Conversation that holds one exchange, to see whether anything of it leaks or changes."""
    live.ask(live.state().id, SECRET)
    return live


# The page and the state


def test_page_and_its_files(live):
    client = browser(live)
    start = client.get("/")
    assert start.status_code == 200
    assert start.headers["content-type"] == "text/html; charset=utf-8"
    assert "<title>IRIS</title>" in start.text
    assert client.get(STYLE).content.startswith(b"/*")


def test_state_is_the_one_of_the_page(asked):
    response = browser(asked, origin=None).get(STATE)
    assert response.status_code == 200
    assert response.json() == {**page(asked.state(), asked.known()), "reports": [], "settings": None}
    assert response.json()["exchanges"][0]["request"] == SECRET


# Requests


def test_request_is_pursued_and_answered_with_the_state(live):
    response = browser(live).post(REQUESTS, json=request_body(live, "Ciao\nIRIS 👋"))
    assert response.status_code == 200
    assert response.json() == {**page(live.state(), live.known()), "reports": [], "settings": None}
    [exchange] = response.json()["exchanges"]
    assert (exchange["request"], exchange["answer"]) == ("Ciao\nIRIS 👋", "Fatto")
    assert exchange["kept"] is False


def test_request_to_keep_in_mind(live):
    response = browser(live).post(REQUESTS, json=request_body(live, keep=True))
    assert response.json()["exchanges"][0]["kept"] is True


def test_very_long_request(live):
    text = "è" * 200_000
    response = browser(live).post(REQUESTS, json=request_body(live, text))
    assert response.status_code == 200
    assert response.json()["exchanges"][0]["request"] == text


@pytest.mark.parametrize("text", ["", " \n\t ", "\u200b"])
def test_blank_request_is_refused(asked, text):
    before = asked.state()
    response = browser(asked).post(REQUESTS, json=request_body(asked, text))
    assert (response.status_code, response.json()) == (422, {"error": "blank"})
    assert asked.state() == before


def test_request_while_working_is_refused():
    live = open_live(spawn=lambda job: None)  # the Run never ends
    client = browser(live)
    client.post(REQUESTS, json=request_body(live))
    before = live.state()
    assert before.working
    response = client.post(REQUESTS, json=request_body(live, "Altro"))
    assert (response.status_code, response.json()) == (409, {"error": "busy"})
    assert live.state() == before


def test_request_returns_before_its_run_ends():
    go = threading.Event()
    threads = []

    class Waiting(ScriptedProvider):
        def complete(self, messages, tools=None):
            assert go.wait(WAIT)
            return super().complete(messages, tools)

    def spawn(job):
        threads.append(threading.Thread(target=job, daemon=True))
        threads[-1].start()

    live = open_live(Waiting([answer("Fatto")]), spawn=spawn)
    client = browser(live)
    try:
        assert client.post(REQUESTS, json=request_body(live)).json()["working"] is True
    finally:
        go.set()
    threads[0].join(WAIT)
    assert client.get(STATE).json()["exchanges"][0]["answer"] == "Fatto"


def test_new_conversation(asked):
    old = asked.state().id
    response = browser(asked).post(RESTART, json={"conversation": old})
    assert response.status_code == 200
    assert response.json() == {**page(asked.state(), asked.known()), "reports": [], "settings": None}
    assert response.json()["id"] != old
    assert response.json()["exchanges"] == []


@pytest.mark.parametrize("path", [REQUESTS, RESTART])
def test_action_on_a_conversation_left_behind_is_refused(asked, path):
    old = asked.state().id
    asked.restart(old)
    before = asked.state()
    body = {"conversation": old} | ({"text": "Ciao", "keep": False} if path == REQUESTS else {})
    response = browser(asked).post(path, json=body)
    assert (response.status_code, response.json()) == (409, {"error": "closed"})
    assert asked.state() == before


OTHER_BODIES = [
    (REQUESTS, {"keep": None}),
    (REQUESTS, {"keep": "true"}),
    (REQUESTS, {"text": [SECRET]}),
    (REQUESTS, {"text": 7}),
    (REQUESTS, {"other": SECRET}),
    (RESTART, {"other": SECRET}),
]


@pytest.mark.parametrize(("path", "change"), OTHER_BODIES)
def test_body_with_a_wrong_or_extra_field_is_refused(live, path, change):
    before = live.state()
    body = request_body(live, SECRET) if path == REQUESTS else {"conversation": before.id}
    response = browser(live).post(path, json=body | change)
    assert (response.status_code, response.json()) == (422, {"error": "invalid"})
    assert live.state() == before


@pytest.mark.parametrize(
    ("path", "missing"),
    [(REQUESTS, "conversation"), (REQUESTS, "text"), (REQUESTS, "keep"), (RESTART, "conversation")],
)
def test_body_with_a_missing_field_is_refused(live, path, missing):
    before = live.state()
    body = request_body(live, SECRET) if path == REQUESTS else {"conversation": before.id}
    del body[missing]
    response = browser(live).post(path, json=body)
    assert (response.status_code, response.json()) == (422, {"error": "invalid"})
    assert live.state() == before


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"null",
        b'["Ricetta del risotto"]',
        b'{"text": "Ricetta del risotto"',
        b'{"text": "Ricetta del risotto \xff"}',
        b"[" * 200_000,
    ],
    ids=["empty", "null", "list", "cut", "not-utf-8", "nested"],
)
@pytest.mark.parametrize("path", [REQUESTS, RESTART])
def test_body_that_is_not_the_declared_json_is_refused(live, path, content):
    before = live.state()
    headers = {"content-type": "application/json"}
    response = browser(live).post(path, content=content, headers=headers)
    assert (response.status_code, response.json()) == (422, {"error": "invalid"})
    assert live.state() == before


def test_body_not_declared_as_json_is_refused(live):
    response = browser(live).post(
        RESTART,
        content=f'{{"conversation": "{live.state().id}"}}',
        headers={"content-type": "text/plain"},
    )
    assert (response.status_code, response.json()) == (422, {"error": "invalid"})


@pytest.mark.parametrize(
    ("field", "status"), [("text", 200), ("conversation", 409)], ids=["text", "conversation"]
)
def test_lone_surrogate_is_never_a_server_error(live, field, status):
    fields = {"conversation": live.state().id, "text": "Ciao", field: "Ciao \\ud83d"}
    body = '{"conversation": "%(conversation)s", "text": "%(text)s", "keep": false}' % fields
    headers = {"content-type": "application/json"}
    response = browser(live).post(REQUESTS, content=body, headers=headers)
    assert response.status_code == status
    if status == 200:
        assert response.json()["exchanges"][0]["request"] == "Ciao \ufffd"


def test_lone_surrogate_of_the_model_is_shown_as_a_space():
    live = open_live(ScriptedProvider([answer("Fatto \ud83d!")]))
    response = browser(live).post(REQUESTS, json=request_body(live))
    assert response.json()["exchanges"][0]["answer"] == "Fatto  !"


# The change of Mode


@pytest.fixture
def own_modes(tmp_path, monkeypatch):
    """Settings with two Modes of the test, and one that cannot be read."""
    modes, _ = own_folders(monkeypatch, tmp_path)
    for name in ("personal", "professional"):
        identity = tmp_path / f"{name}.md"
        identity.write_text(f"I am {name}.", encoding="utf-8")
        write_mode(modes, name, identity=str(identity), tools=["save_note"])
    (modes / "broken.toml").write_text("other = 1", encoding="utf-8")
    return load_settings(environ={}, env_file=tmp_path / "none")


def mode_body(live, mode="professional") -> dict:
    return {"conversation": live.state().id, "mode": mode}


def test_change_of_mode_holds_from_the_next_request(own_modes):
    provider = ScriptedProvider([answer("Uno"), answer("Due")])
    live = open_live(provider)
    client = browser(live, settings=own_modes)
    client.post(REQUESTS, json=request_body(live, SECRET))
    response = client.post(MODE, json=mode_body(live))
    assert response.status_code == 200 and response.json() == client.get(STATE).json()
    assert response.json()["exchanges"][0]["request"] == SECRET and live.mode().name == "professional"
    client.post(REQUESTS, json=request_body(live, "E poi?"))
    messages, tools = provider.requests[-1]
    assert messages[0]["content"] == "I am professional."
    assert SECRET in messages[1]["content"] and messages[2]["content"] == "Uno"
    assert {tool["name"] for tool in tools} == {"save_note", "read_archive"}


@pytest.mark.parametrize("mode", ["broken", "missing", "", "../professional", "\ud83d"])
def test_change_to_a_mode_that_cannot_be_read_is_refused(asked, own_modes, mode):
    before, worn = asked.state(), asked.mode()
    body = json.dumps(mode_body(asked, mode))
    response = browser(asked, settings=own_modes).post(
        MODE, content=body, headers={"content-type": "application/json"}
    )
    assert (response.status_code, response.json()) == (422, {"error": "mode"})
    assert asked.state() is before and asked.mode() is worn


def test_change_of_mode_without_settings_is_refused(asked):
    response = browser(asked).post(MODE, json=mode_body(asked))
    assert (response.status_code, response.json()) == (422, {"error": "mode"})


def test_change_of_mode_refused_as_any_other_action(own_modes):
    live = open_live(spawn=lambda job: None)  # the Run never ends
    client = browser(live, settings=own_modes)
    old = mode_body(live)
    client.post(RESTART, json={"conversation": live.state().id})
    response = client.post(MODE, json=old)
    assert (response.status_code, response.json()) == (409, {"error": "closed"})
    client.post(REQUESTS, json=request_body(live))
    response = client.post(MODE, json=mode_body(live))
    assert (response.status_code, response.json()) == (409, {"error": "busy"})
    assert live.mode().name == "personal" and live.mode().prompt == "You are IRIS."


@pytest.mark.parametrize(("error", "status", "code"), [(Unsaved, 409, "unsaved"), (DatabaseError, 503, "memory")])
def test_change_of_mode_that_cannot_be_made_says_why(live, own_modes, monkeypatch, error, status, code):
    def refused(conversation, mode):
        raise error("x")

    monkeypatch.setattr(live, "change_mode", refused)
    response = browser(live, settings=own_modes).post(MODE, json=mode_body(live))
    assert (response.status_code, response.json()) == (status, {"error": code})


@pytest.mark.parametrize("change", [{"mode": None}, {"mode": 7}, {"conversation": None}, {"other": SECRET}])
def test_change_of_mode_with_another_body_is_refused(live, own_modes, change):
    response = browser(live, settings=own_modes).post(MODE, json=mode_body(live) | change)
    assert (response.status_code, response.json()) == (422, {"error": "invalid"})


@pytest.mark.parametrize("origin", [None, "null", "http://evil.example", "http://127.0.0.1:8700"])
def test_change_of_mode_from_another_site_is_refused(asked, own_modes, origin):
    before, worn = asked.state(), asked.mode()
    assert_forbidden(browser(asked, origin=origin, settings=own_modes).post(MODE, json=mode_body(asked)))
    assert asked.state() is before and asked.mode() is worn


def test_change_of_mode_on_a_page_no_longer_open_is_told_so_also_for_a_broken_mode(asked, own_modes):
    body = mode_body(asked, "broken") | {"conversation": "gone"}
    response = browser(asked, settings=own_modes).post(MODE, json=body)
    assert (response.status_code, response.json()) == (409, {"error": "closed"})


def test_the_state_holds_the_settings_when_the_modes_are_known(live, own_modes):
    assert browser(live).get(STATE).json()["settings"] is None
    shown = browser(live, settings=own_modes).get(STATE).json()["settings"]
    assert shown["mode"] == "Personale"
    assert [(c["key"], c["in_use"], c["problem"] is None) for c in shown["cards"]] == [
        ("personal", True, True), ("professional", False, True), ("broken", False, False),
    ]


# Who may reach it


@pytest.mark.parametrize("host", ["localhost:8700", "127.0.0.1:8700"])
def test_hosts_of_this_computer(live, host):
    client = browser(live, origin=f"http://{host}")
    for path in ("/", STATE, STYLE):
        assert client.get(path, headers={"host": host}).status_code == 200
    response = client.post(REQUESTS, json=request_body(live), headers={"host": host})
    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/", STATE, STYLE, "/missing"])
@pytest.mark.parametrize(
    "host",
    [
        "evil.example:8700",
        "localhost",
        "localhost:8701",
        "[::1]:8700",
        "localhost:8700.evil.example",
        "evil.example@localhost:8700",
        "",
    ],
)
def test_other_hosts_are_refused(asked, path, host):
    assert_forbidden(browser(asked).get(path, headers={"host": host}))


@pytest.mark.parametrize("path", [REQUESTS, RESTART])
def test_action_to_another_host_is_refused(asked, path):
    before = asked.state()
    host = "evil.example:8700"
    body = request_body(asked) if path == REQUESTS else {"conversation": before.id}
    client = browser(asked, origin=f"http://{host}")
    assert_forbidden(client.post(path, json=body, headers={"host": host}))
    assert asked.state() == before


@pytest.mark.parametrize("path", [REQUESTS, RESTART])
@pytest.mark.parametrize(
    "origin",
    [
        None,
        "null",
        "",
        "http://evil.example",
        "http://localhost:8701",
        "https://localhost:8700",
        "http://127.0.0.1:8700",
    ],
)
def test_action_from_elsewhere_is_refused(asked, path, origin):
    before = asked.state()
    body = request_body(asked) if path == REQUESTS else {"conversation": before.id}
    assert_forbidden(browser(asked, origin=origin).post(path, json=body))
    assert asked.state() == before


@pytest.mark.parametrize("method", ["OPTIONS", "PUT", "DELETE", "PATCH", "TRACE"])
def test_every_other_method_needs_the_origin(live, method):
    assert_forbidden(browser(live, origin="http://evil.example").request(method, STATE))


def test_reading_needs_no_origin_but_shares_nothing_with_another(asked):
    response = browser(asked, origin="http://evil.example").get(STATE)
    assert response.status_code == 200
    assert_protected(response)


def raw_status(app, method: str, headers: list[tuple[bytes, bytes]]) -> int:
    """The status of a request with exactly these headers, which a client could merge."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": STATE,
        "raw_path": STATE.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
    }
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent[0]["status"]


def test_host_and_origin_are_given_exactly_once(live):
    app = create_app(live, 8700)
    host, origin = (b"host", b"localhost:8700"), (b"origin", HERE.encode())
    assert raw_status(app, "GET", [host]) == 200
    assert raw_status(app, "GET", []) == 403
    assert raw_status(app, "GET", [host, host]) == 403
    assert raw_status(app, "GET", [host, (b"host", b"evil.example")]) == 403
    assert raw_status(app, "POST", [host, origin]) == 422
    assert raw_status(app, "POST", [host, origin, origin]) == 403
    assert raw_status(app, "POST", [host, (b"origin", b"null"), origin]) == 403


@pytest.mark.parametrize("path", ["/", STATE, "/ws"])
def test_web_socket_is_refused_even_where_one_is_served(live, path):
    client = browser(live)

    @client.app.websocket("/ws")
    async def accept(socket: WebSocket):
        await socket.accept()

    with pytest.raises(WebSocketDisconnect), client.websocket_connect(f"ws://localhost:8700{path}"):
        pass


# Headers, and what is not served


def test_headers_on_every_answer(live, monkeypatch):
    client = browser(live, raise_server_exceptions=False)
    answers = [
        client.get("/"),
        client.get(STATE),
        client.get(STYLE),
        client.get(STYLE, headers={"if-none-match": client.get(STYLE).headers["etag"]}),
        client.post(REQUESTS, json=request_body(live)),
        client.get(STATE, headers={"host": "evil.example"}),
        client.get("/missing"),
        client.get("/static/missing.js"),
        client.put(STATE),
        client.post(REQUESTS, json={}),
    ]

    def broken(*args, **options):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(server, "page", broken)
    answers.append(client.get(STATE))
    codes = [response.status_code for response in answers]
    assert codes == [200, 200, 200, 304, 200, 403, 404, 404, 405, 422, 500]
    for response in answers:
        assert_protected(response)
    assert SECRET not in answers[-1].text


@pytest.mark.parametrize("path", ["/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"])
def test_no_automatic_documentation(live, path):
    assert browser(live).get(path).status_code == 404


@pytest.mark.parametrize(
    "path",
    [
        "/static/../server.py",
        "/static/%2e%2e/server.py",
        "/static/..%2fserver.py",
        "/static/%2e%2e%2fserver.py",
        "/static//etc/passwd",
        "/static/",
    ],
)
def test_no_file_outside_the_static_ones(live, path):
    response = browser(live).get(path)
    assert response.status_code == 404
    assert "def " not in response.text and "root:" not in response.text


# Faults of the model


@pytest.mark.parametrize(
    ("error", "told"),
    [(ProviderError("down"), "down"), (ConfigError("no key"), "no key")],
)
def test_after_a_fault_of_the_model_the_next_request_is_answered(error, told):
    class Faulty(ScriptedProvider):
        def complete(self, messages, tools=None):
            if not self.requests:
                self.requests.append((messages, tools))
                raise error
            return super().complete(messages, tools)

    live = open_live(Faulty([answer("Fatto")]))
    client = browser(live)
    failed = client.post(REQUESTS, json=request_body(live))
    assert failed.status_code == 200
    assert told in failed.json()["exchanges"][0]["details"]
    again = client.post(REQUESTS, json=request_body(live)).json()
    assert again["working"] is False
    assert again["exchanges"][1]["answer"] == "Fatto"


def test_records_are_in_the_state():
    note = ("save_note", {"content": "Risotto", "tags": []})
    live = open_live(ScriptedProvider([calls(note), answer("Fatto")]))
    response = browser(live).post(REQUESTS, json=request_body(live))
    assert response.json()["records"]["notes"][0]["title"] == "Risotto"


# decisions: approving or denying a Pending call

DECISIONS = "/api/decisions"
MESSAGE = ("send_message", {"to": "Marta", "text": "Arrivo alle 8"})


def waiting_for_a_decision():
    """A Conversation whose Run waits on a Pending call; its threads and a way to see the outbox."""
    threads = []

    def spawn(job) -> None:
        threads.append(threading.Thread(target=job, daemon=True))
        threads[-1].start()

    live = open_live(ScriptedProvider([calls(MESSAGE), answer("Fatto")]), spawn=spawn)
    live.ask(live.state().id, "Scrivi a Marta")
    deadline = time.monotonic() + WAIT
    while live.state().pending is None:
        assert time.monotonic() < deadline, "no Pending call"
        time.sleep(0.001)
    return live, threads


def decision(live, approve: bool, number: int | None = None) -> dict:
    return {
        "conversation": live.state().id,
        "number": live.state().pending.number if number is None else number,
        "approve": approve,
    }


def end(live, threads) -> list:
    """Let the Run end and return what was sent."""
    for thread in threads:
        thread.join(WAIT)
    return live.close()[1]["messages"]


def test_a_yes_from_the_page_sends_the_message():
    live, threads = waiting_for_a_decision()
    response = browser(live).post(DECISIONS, json=decision(live, True))
    assert response.status_code == 200
    assert response.json()["pending"] is None
    assert_protected(response)
    (message,) = end(live, threads)
    assert message["text"] == "Arrivo alle 8"


@pytest.mark.parametrize("origin", ["http://localhost:9999", "http://evil.example", None])
def test_a_yes_from_another_origin_or_with_none_is_refused(origin):
    live, threads = waiting_for_a_decision()
    pending = page(live.state())["pending"]
    response = browser(live, origin=origin).post(DECISIONS, json=decision(live, True))
    assert_forbidden(response)
    assert page(live.state())["pending"] == pending
    live.decide(live.state().id, pending["number"], approve=False)
    assert end(live, threads) == []


def test_a_no_then_a_yes_on_the_same_number_is_not_open():
    live, threads = waiting_for_a_decision()
    client = browser(live)
    body = decision(live, False)
    assert client.post(DECISIONS, json=body).status_code == 200
    again = client.post(DECISIONS, json={**body, "approve": True})
    assert (again.status_code, again.json()) == (409, {"error": "not_open"})
    assert_protected(again)
    outcomes = [m["outcome"] for m in client.get(STATE).json()["exchanges"][0]["messages"]]
    assert outcomes == ["denied"]
    assert end(live, threads) == []


def test_a_decision_on_another_conversation_is_closed():
    live, threads = waiting_for_a_decision()
    body = {**decision(live, True), "conversation": "other"}
    response = browser(live).post(DECISIONS, json=body)
    assert (response.status_code, response.json()) == (409, {"error": "closed"})
    assert page(live.state())["pending"] is not None
    live.decide(live.state().id, live.state().pending.number, approve=False)
    assert end(live, threads) == []


def test_a_yes_after_a_restart_names_a_closed_conversation():
    live, threads = waiting_for_a_decision()
    client = browser(live)
    old = decision(live, True)
    restarted = client.post(RESTART, json={"conversation": old["conversation"]})
    assert restarted.status_code == 200
    response = client.post(DECISIONS, json=old)
    assert (response.status_code, response.json()) == (409, {"error": "closed"})
    assert end(live, threads) == []
    assert live.state().exchanges == ()


@pytest.mark.parametrize(
    "body",
    [
        {"conversation": "x", "number": 1},
        {"conversation": "x", "number": 1, "approve": "yes"},
        {"conversation": "x", "number": "1", "approve": True},
        {"conversation": "x", "number": 1, "approve": True, "extra": 1},
    ],
)
def test_an_invalid_decision_is_refused(body):
    live, threads = waiting_for_a_decision()
    response = browser(live).post(DECISIONS, json=body)
    assert (response.status_code, response.json()) == (422, {"error": "invalid"})
    live.decide(live.state().id, live.state().pending.number, approve=False)
    assert end(live, threads) == []


def test_a_question_on_a_file_is_not_drawn_yet_and_the_page_still_answers(tmp_path):
    workspace = Workspace(tmp_path / "files", "anna")
    workspace.create("appunti.md", b"vecchio")
    threads = []

    def spawn(job):
        threads.append(threading.Thread(target=job, daemon=True))
        threads[-1].start()

    replaced = ("write_file", {"path": "appunti.md", "content": "nuovo"})
    live = LiveConversation(
        ScriptedProvider([calls(replaced), answer("Fatto.")]), a_mode("You are IRIS."), policy=ContextPolicy(),
        controller=TurnController(), spawn=spawn, workspace=workspace,
    )  # fmt: skip
    client = browser(live)
    client.post(REQUESTS, json=request_body(live))
    deadline = time.monotonic() + WAIT
    while live.state().pending is None:
        assert time.monotonic() < deadline, "the file was never asked about"
        time.sleep(0.001)
    response = client.get(STATE)
    shown = response.json()
    assert response.status_code == 200 and shown["working"]
    assert (shown["pending"], shown["waiting"], shown["exchanges"][0]["messages"]) == (None, [], [])
    body = {"conversation": shown["id"], "number": live.state().pending.number, "approve": True}
    assert client.post("/api/decisions", json=body).status_code == 200
    threads[0].join(WAIT)
    assert (workspace.folder / "appunti.md").read_bytes() == b"nuovo"
    ended = client.get(STATE).json()["exchanges"][0]
    assert ended["messages"] == [] and [s["status"] for s in ended["steps"]] == ["done"]
