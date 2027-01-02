"""The demo of the page: a simulated model, the real identity, no key and no network."""

import signal
import socket
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

import iris.demo_pagina as demo
from iris.config import PROJECT_ROOT
from iris.harness.compaction import SUMMARY_INSTRUCTIONS
from iris.harness.gateway import ProviderError
from iris.planning import todos
from iris.tools import documents, files, send_message
from iris.web.server import create_app
from iris.web.view import page
from iris.workspace.workspace import Workspace
from tests.fakes import Answering

HERE = "http://localhost:8700"
MODES = ("personal", "professional")
RECIPE, REMINDER, MESSAGE, ENDLESS, FAILURE, STORY, RECIPE_AND_MESSAGE = demo.REQUESTS
FILE_REQUESTS = (demo.FILE_REQUEST, demo.REPLACE_REQUEST, demo.DELETE_REQUEST, demo.PLAN_REQUEST)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def answering_live(approve: bool = False):
    """The demo's Conversation; each request is pursued before `ask` returns, each message
    answered with `approve`."""
    spawn = Answering(approve=approve, timeout=10)
    spawn.live = demo.demo_live(pause=0, spawn=spawn)
    return spawn.live


def page_of(live, **options) -> TestClient:
    """The page of `live` with the settings the demo serves, so that its Mode can be changed."""
    app = create_app(live, 8700, settings=demo.demo_settings(), **options)
    return TestClient(app, base_url=HERE, headers={"origin": HERE})


@pytest.fixture
def client():
    return page_of(answering_live())


def choose(client, mode: str) -> None:
    """The person passes to a Mode in the page."""
    body = {"conversation": client.get("/api/conversation").json()["id"], "mode": mode}
    assert client.post("/api/mode", json=body).status_code == 200


def send(client, text: str) -> dict:
    state = client.get("/api/conversation").json()
    body = {"conversation": state["id"], "text": text, "keep": False}
    response = client.post("/api/requests", json=body)
    assert response.status_code == 200
    return response.json()["exchanges"][-1]


def assert_no_restart(exchanges) -> None:
    assert not any(e["notice"] and e["notice"].startswith("Ho ricominciato") for e in exchanges)


@pytest.mark.parametrize(
    ("mode", "skill", "said", "never"),
    [("personal", "Lista della spesa", "Dimmi cosa hai", " Le "), ("professional", "Resoconto di riunione", "Vuole che Le", "Dimmi")],
)
def test_the_skill_request_loads_a_skill_of_the_mode_and_answers_in_its_manner(client, mode, skill, said, never):
    choose(client, mode)
    exchange = send(client, demo.SKILL_REQUEST)
    assert [step["status"] for step in exchange["steps"]] == ["done"]
    assert f"«{skill}»" in exchange["steps"][0]["text"]
    assert said in exchange["answer"] and never not in exchange["answer"]


def test_the_same_request_after_a_change_of_mode_is_answered_in_the_other_manner(client):
    first = send(client, demo.SKILL_REQUEST)
    choose(client, "professional")
    second = send(client, demo.SKILL_REQUEST)
    choose(client, "personal")
    third = send(client, demo.SKILL_REQUEST)
    assert first["answer"] != second["answer"] and third["answer"] == first["answer"]
    assert first["steps"][0]["text"] != second["steps"][0]["text"]


@pytest.mark.parametrize(
    "script",
    [
        ["professional"] * 4,
        ["personal", "professional"] * 3,
        [*[("personal", text) for text in demo.REQUESTS], "personal", "professional", "personal"],
    ],
    ids=["one Mode", "back and forth", "after the seven"],
)
def test_the_skill_request_sent_again_leaves_no_restart_and_loads_once(client, script):
    for step in script:
        mode, text = (step, demo.SKILL_REQUEST) if isinstance(step, str) else step
        choose(client, mode)
        exchange = send(client, text)
        assert_no_restart([exchange])
        if text == demo.SKILL_REQUEST:
            assert [s["status"] for s in exchange["steps"]] == ["done"]


def test_the_person_s_configuration_does_not_enter_the_demo(monkeypatch):
    monkeypatch.setenv("IRIS_MODE", "professional")
    monkeypatch.setenv("IRIS_IDENTITY", "no-such-file.md")
    assert demo.demo_settings().mode is None and demo.demo_settings().identity_path is None
    state = page_of(answering_live()).get("/api/conversation").json()
    assert state["settings"]["mode"] == "Personale"


@pytest.mark.parametrize("mode", MODES)
def test_the_suggested_requests_and_the_skill_leave_no_restart(client, mode):
    choose(client, mode)
    shown = [send(client, text) for text in (*demo.REQUESTS, demo.SKILL_REQUEST) * 2]
    assert any(e["notice"] for e in shown)
    assert_no_restart(shown)
    assert all(e["details"] is None for e in shown if e["request"] != FAILURE)


def test_a_search_a_note_and_an_answer(client):
    exchange = send(client, RECIPE)
    assert [step["status"] for step in exchange["steps"]] == ["done", "done"]
    assert [step["text"] for step in exchange["steps"]][1] == "Ha salvato una nota"
    assert "nota" in exchange["answer"]
    assert [note["title"] for note in client.get("/api/conversation").json()["records"]["notes"]]


def test_a_reminder_refused_and_then_set(client):
    exchange = send(client, REMINDER)
    assert [step["status"] for step in exchange["steps"]] == ["failed", "done"]
    assert exchange["steps"][0]["detail"] == "due_at: the timezone offset is missing"
    assert "domani alle 9" in exchange["answer"]


def test_a_message_denied_and_said_not_sent(client):
    exchange = send(client, MESSAGE)
    assert [step["status"] for step in exchange["steps"]] == ["denied"]
    assert exchange["asked"][0]["title"] == "Messaggio non inviato"
    assert exchange["answer"] == "Non ho inviato il messaggio a Marta: hai scelto di non inviarlo."
    assert len(client.get("/api/conversation").json()["outbox"]["missed"]) == 1


def test_a_message_approved_and_said_sent():
    client = TestClient(create_app(answering_live(approve=True), 8700), base_url=HERE, headers={"origin": HERE})
    exchange = send(client, MESSAGE)
    assert [step["status"] for step in exchange["steps"]] == ["done"]
    assert exchange["asked"][0]["title"] == "Messaggio inviato"
    assert exchange["answer"] == "Ho inviato il messaggio a Marta."


def test_a_message_approved_that_fails_is_said_not_sent_in_iris_voice(monkeypatch):
    """IRIS speaks of herself in the feminine, as in the texts of the page."""
    real = send_message._SendMessage.resolve

    def fail():
        raise RuntimeError("telegram is down")

    def down(self, to, text, channel=None):  # the recipient is found, and then the sending fails
        return replace(real(self, to, text, channel), run=fail)

    monkeypatch.setattr(send_message._SendMessage, "resolve", down)
    client = TestClient(create_app(answering_live(approve=True), 8700), base_url=HERE, headers={"origin": HERE})
    exchange = send(client, MESSAGE)
    assert [step["status"] for step in exchange["steps"]] == ["failed"]
    assert exchange["answer"] == "Non sono riuscita a inviare il messaggio a Marta."


def test_a_note_and_a_message_in_the_same_turn_the_message_waits():
    live = demo.demo_live(pause=0)
    try:
        state = live.state()
        live.ask(state.id, RECIPE_AND_MESSAGE)
        deadline = time.monotonic() + 10
        while live.state().pending is None:
            assert time.monotonic() < deadline, "the message was never asked"
            time.sleep(0.01)
        shown = page(live.state())
        steps = shown["exchanges"][-1]["steps"]
        assert [s["text"] for s in steps][:1] == ["Ha salvato una nota"]
        assert shown["pending"]["yes"] == "Invia a Marta"
        assert not shown["exchanges"][-1]["ended"]
        live.decide(state.id, shown["pending"]["number"], approve=True)
        while not live.state().exchanges[-1].ended:
            assert time.monotonic() < deadline, "the Turn never ended"
            time.sleep(0.01)
        exchange = page(live.state())["exchanges"][-1]
        assert [s["status"] for s in exchange["steps"]] == ["done", "done"]
        assert exchange["answer"] == "Ho inviato il messaggio a Marta."
    finally:
        live.close()


def test_the_seventh_request_denied_keeps_the_note():
    client = TestClient(create_app(answering_live(), 8700), base_url=HERE, headers={"origin": HERE})
    exchange = send(client, RECIPE_AND_MESSAGE)
    assert [s["status"] for s in exchange["steps"]] == ["done", "denied"]
    assert exchange["answer"] == "Non ho inviato il messaggio a Marta: hai scelto di non inviarlo."
    assert [n["title"] for n in client.get("/api/conversation").json()["records"]["notes"]]


def test_searches_until_the_limit(client):
    exchange = send(client, ENDLESS)
    assert len(exchange["steps"]) == 5
    assert exchange["stopped"] and "limite di 5 turni" in exchange["answer"]


def test_a_model_that_does_not_answer(client):
    exchange = send(client, FAILURE)
    assert exchange["steps"] == []
    assert exchange["details"] == "Il modello simulato non risponde."


def test_a_long_story(client):
    answer = send(client, STORY)["answer"]
    assert len(answer.split("\n\n")) >= 3


@pytest.mark.parametrize("text", ["Ciao", "x" * 300])
def test_anything_else_says_it_is_simulated(client, text):
    answer = send(client, text)["answer"]
    assert "simulato" in answer and all(request in answer for request in demo.REQUESTS)


def test_the_answer_depends_only_on_the_messages():
    provider = demo.DemoProvider(pause=0)
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": RECIPE}]
    assert provider.complete(messages, [{}]) == provider.complete(messages, [{}])


def test_a_summary_request_gets_a_short_summary():
    provider = demo.DemoProvider(pause=0)
    messages = [
        {"role": "system", "content": SUMMARY_INSTRUCTIONS},
        {"role": "user", "content": RECIPE},
    ]
    response = provider.complete(messages)
    assert response.finish_reason == "stop" and not response.tool_calls
    assert 0 < len(response.content) < 200


def test_the_model_that_does_not_answer_raises():
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": FAILURE}]
    with pytest.raises(ProviderError):
        demo.DemoProvider(pause=0).complete(messages, [{}])


def test_pause_is_kept_between_steps(monkeypatch):
    slept = []
    monkeypatch.setattr(demo.time, "sleep", slept.append)
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": "Ciao"}]
    demo.DemoProvider(pause=0.5).complete(messages, [{}])
    assert slept == [0.5]


def test_eleven_requests_compact_the_context_without_a_budget_error(client):
    texts = [*demo.REQUESTS, *[STORY] * 4]
    exchanges = [send(client, text) for text in texts]
    state = client.get("/api/conversation").json()
    assert len(exchanges) == len(texts) == 11
    assert any(e["notice"] for e in state["exchanges"])  # the summary of the older messages
    assert all(e["details"] is None for e in state["exchanges"] if e["request"] != FAILURE)
    assert all(e["answer"] for e in exchanges)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", [demo.REQUESTS, demo.REQUESTS[::-1], (STORY, *demo.REQUESTS[:5])])
def test_the_suggested_requests_sent_once_show_a_summary(client, order, mode):
    choose(client, mode)
    exchanges = [send(client, text) for text in order]
    state = client.get("/api/conversation").json()
    assert any(e["notice"] for e in state["exchanges"])
    assert all(e["details"] is None for e in exchanges if e["request"] != FAILURE)
    assert_no_restart(exchanges)


@pytest.mark.parametrize("mode", MODES)
def test_twenty_requests_summarise_without_a_restart(client, mode):
    choose(client, mode)
    assert_no_restart([send(client, text) for text in [*demo.REQUESTS, *[STORY] * 14]])


def test_main_says_the_model_is_simulated(monkeypatch, capsys):
    served = []

    def serve(live, listener, port, files, workspace, settings):
        served.append(port)
        listener.close()
        page = TestClient(create_app(live, port, files, workspace, settings), base_url=HERE.replace("8700", str(port)))
        assert page.get("/api/conversation").json()["settings"]["mode"] == "Personale"
        body = {"conversation": page.get("/api/conversation").json()["id"], "mode": "professional"}
        origin = {"origin": HERE.replace("8700", str(port))}
        assert page.post("/api/mode", json=body, headers=origin).status_code == 200

    monkeypatch.setattr(demo, "serve", serve)
    port = free_port()
    before = signal.getsignal(signal.SIGINT)
    assert demo.main(["--port", str(port)]) == 0
    err = capsys.readouterr().err
    assert served == [port]
    assert "simulated" in err and all(request in err for request in (*demo.REQUESTS, demo.SKILL_REQUEST, demo.TABLE_REQUEST, demo.DOCUMENT_REQUEST, *FILE_REQUESTS))
    assert signal.getsignal(signal.SIGINT) is before


def test_main_needs_no_environment(monkeypatch, capsys):
    for name in ("IRIS_PROVIDER", "IRIS_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(demo, "serve", lambda live, listener, *others: listener.close())
    assert demo.main(["--port", str(free_port())]) == 0


def test_a_port_that_is_not_valid(capsys):
    assert demo.main(["--port", "80"]) == 1
    assert capsys.readouterr().err == "iris: --port must be a whole number from 1024 to 65535\n"


def test_a_busy_port(capsys):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        assert demo.main(["--port", str(busy.getsockname()[1])]) == 1
    assert "is not available" in capsys.readouterr().err


def test_as_a_command_it_serves_and_ends_on_ctrl_c():
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "iris.demo_pagina", "--port", str(port)],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline() == f"http://localhost:{port}\n"
        process.send_signal(signal.SIGINT)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=10) == 0
        assert "simulated" in process.stderr.read()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.fixture
def rome(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Rome")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize(
    ("today", "offset"),
    [(datetime(2027, 3, 27, 15), "+02:00"), (datetime(2027, 10, 30, 15), "+01:00")],
)
def test_the_reminder_is_at_nine_also_when_the_clocks_change(rome, today, offset):
    due = demo._tomorrow_at_nine(today)
    assert due.isoformat() == f"{today.replace(day=today.day + 1, hour=9).date()}T09:00:00{offset}"


@pytest.mark.parametrize("where", ["open_socket", "demo_live"])
def test_ctrl_c_before_serving_ends_with_no_trace(monkeypatch, capsys, where):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(demo, where, interrupted)
    before = signal.getsignal(signal.SIGINT)
    assert demo.main(["--port", str(free_port())]) == 0
    assert capsys.readouterr().err == ""
    assert signal.getsignal(signal.SIGINT) is before


def test_the_readme_and_the_module_name_every_kind_of_request_to_try():
    readme = " ".join((PROJECT_ROOT / "README.md").read_text(encoding="utf-8").split())
    told = readme.split("Demo of the page:")[1].split("Page (`web-conversation`)")[0]
    for words in ("something to remember", "a question on the documents", "a summary in PDF", "an image or a PDF attached", "Impostazioni", "loads a Skill", "a file written", "replaced", "deleted", "a Plan"):
        assert words in told
    assert "an image or a PDF attached" in " ".join(demo.__doc__.split())


def on_files(root, approve: bool = False) -> tuple[TestClient, Workspace]:
    """The demo as its command serves it, but for the documents it searches and the Attachments."""
    workspace = Workspace.for_user("local", root=root)
    spawn = Answering(approve=approve, timeout=10)
    spawn.live = demo.demo_live(pause=0, spawn=spawn, workspace=workspace)
    app = create_app(spawn.live, 8700, workspace=workspace)
    return TestClient(app, base_url=HERE, headers={"origin": HERE}), workspace


@pytest.fixture
def with_workspace(tmp_path):
    return on_files(tmp_path)


def held(workspace: Workspace, name: str) -> str | None:
    file = workspace.folder / name
    return file.read_text(encoding="utf-8") if file.is_file() else None


def statuses(exchange: dict) -> list[str]:
    return [step["status"] for step in exchange["steps"]]


@pytest.mark.parametrize("approve", [False, True])
def test_a_file_is_written_and_the_second_time_it_asks(tmp_path, approve):
    client, workspace = on_files(tmp_path, approve)
    first = send(client, demo.FILE_REQUEST)
    assert statuses(first) == ["done"] and first["asked"] == []
    assert first["answer"] == "Ho scritto la lista della spesa in spesa.md."
    written = held(workspace, "spesa.md")
    assert written

    again = send(client, demo.FILE_REQUEST)
    assert len(again["asked"]) == 1 and held(workspace, "spesa.md") == written
    assert again["answer"] == (
        "Ho sostituito spesa.md." if approve else "Non ho sostituito spesa.md: hai scelto di non farlo."
    )


@pytest.mark.parametrize("approve", [False, True])
def test_a_file_is_replaced_only_with_a_yes(tmp_path, approve):
    client, workspace = on_files(tmp_path, approve)
    send(client, demo.FILE_REQUEST)
    before = held(workspace, "spesa.md")
    exchange = send(client, demo.REPLACE_REQUEST)
    assert len(exchange["asked"]) == 1
    if approve:
        assert statuses(exchange) == ["done"] and held(workspace, "spesa.md") != before
        assert exchange["answer"] == "Ho sostituito spesa.md."
    else:
        assert statuses(exchange) == ["denied"] and held(workspace, "spesa.md") == before
        assert exchange["answer"] == "Non ho sostituito spesa.md: hai scelto di non farlo."


def test_replacing_a_file_that_is_not_there_creates_it_and_says_so(with_workspace):
    client, workspace = with_workspace
    exchange = send(client, demo.REPLACE_REQUEST)
    assert exchange["asked"] == [] and held(workspace, "spesa.md")
    assert exchange["answer"] == "spesa.md non c'era: l'ho creato."


@pytest.mark.parametrize("approve", [False, True])
def test_a_file_is_deleted_only_with_a_yes(tmp_path, approve):
    client, workspace = on_files(tmp_path, approve)
    send(client, demo.FILE_REQUEST)
    exchange = send(client, demo.DELETE_REQUEST)
    assert len(exchange["asked"]) == 1
    assert (held(workspace, "spesa.md") is None) is approve
    assert exchange["answer"] == (
        "Ho cancellato spesa.md." if approve else "Non ho cancellato spesa.md: hai scelto di non farlo."
    )


def test_deleting_a_file_that_is_not_there(with_workspace):
    client, _ = with_workspace
    exchange = send(client, demo.DELETE_REQUEST)
    assert statuses(exchange) == ["failed"] and exchange["asked"] == []
    assert exchange["answer"] == "spesa.md non c'è: non ho cancellato niente."


@pytest.mark.parametrize(
    ("request_", "answer"),
    [
        (demo.REPLACE_REQUEST, "Non ho sostituito spesa.md: nel frattempo è cambiato, e l'ho lasciato com'è."),
        (demo.DELETE_REQUEST, "Non ho cancellato spesa.md: nel frattempo è cambiato, e l'ho lasciato com'è."),
    ],
    ids=["replace", "delete"],
)
def test_a_yes_to_a_file_changed_meanwhile(tmp_path, request_, answer):
    workspace = Workspace.for_user("local", root=tmp_path)
    live = demo.demo_live(pause=0, workspace=workspace)
    try:
        number = live.state().id
        deadline = time.monotonic() + 10

        def wait(for_) -> None:
            while not for_():
                assert time.monotonic() < deadline, "the Run never got there"
                time.sleep(0.01)

        live.ask(number, demo.FILE_REQUEST)
        wait(lambda: live.state().exchanges[-1].ended)
        live.ask(number, request_)
        wait(lambda: live.state().pending is not None)
        (workspace.folder / "spesa.md").write_text("di un altro\n", encoding="utf-8")
        live.decide(number, live.state().pending.number, approve=True)
        wait(lambda: live.state().exchanges[-1].ended)
        assert page(live.state())["exchanges"][-1]["answer"] == answer
        assert held(workspace, "spesa.md") == "di un altro\n"
    finally:
        live.close()


@pytest.mark.parametrize("approve", [False, True])
def test_a_document_created_and_then_asked_about(tmp_path, approve):
    client, workspace = on_files(tmp_path, approve)
    exchange = send(client, demo.DOCUMENT_REQUEST)
    assert exchange["answer"] == "Ho preparato il riepilogo: riepilogo.pdf"
    assert [step["text"] for step in exchange["steps"]] == ["Ha creato il documento riepilogo.pdf"]
    assert exchange["documents"] == [{"name": "riepilogo.pdf", "path": "riepilogo.pdf", "there": True}]
    data = (workspace.folder / "riepilogo.pdf").read_bytes()
    assert data.startswith(b"%PDF") and client.get("/api/files/riepilogo.pdf").content == data

    again = send(client, demo.DOCUMENT_REQUEST)
    assert len(again["asked"]) == 1
    if approve:
        assert statuses(again) == ["done"] and again["answer"] == "Ho preparato il riepilogo: riepilogo.pdf"
    else:
        assert statuses(again) == ["denied"] and again["documents"] == []
        assert again["answer"] == "Non ho sostituito riepilogo.pdf: hai scelto di non farlo."
        assert (workspace.folder / "riepilogo.pdf").read_bytes() == data


@pytest.mark.parametrize("approve", [False, True])
def test_a_task_with_a_plan_ends_in_a_document_and_asked_again_follows_the_answer(tmp_path, approve):
    client, workspace = on_files(tmp_path, approve)
    exchange = send(client, demo.PLAN_REQUEST)
    assert not exchange["stopped"] and exchange["asked"] == []
    assert statuses(exchange) == ["done"] * 7
    assert exchange["answer"] == "Ho seguito il piano fino in fondo: il resoconto è in resoconto.pdf."
    assert (workspace.folder / "resoconto.pdf").read_bytes().startswith(b"%PDF")
    plan = held(workspace, "plan.md")
    assert [step.status for step in todos.read_plan(plan)] == ["DONE"] * 3

    again = send(client, demo.PLAN_REQUEST)
    assert not again["stopped"]
    if approve:
        assert len(again["asked"]) == 2 and again["answer"] == exchange["answer"]
    else:
        assert again["answer"] == "Mi sono fermata: hai scelto di non sostituire un file, e il piano resta a quel passo."
        assert [step.status for step in todos.read_plan(held(workspace, "plan.md"))] == ["DONE", "IN_PROGRESS", "PENDING"]


def test_a_task_with_a_plan_leaves_the_person_s_plan_alone(with_workspace):
    client, workspace = with_workspace
    workspace.folder.mkdir(parents=True, exist_ok=True)
    (workspace.folder / "plan.md").write_text("il mio piano\n", encoding="utf-8")
    exchange = send(client, demo.PLAN_REQUEST)
    assert exchange["answer"] == "Mi sono fermata: un passo non è riuscito."
    assert held(workspace, "plan.md") == "il mio piano\n" and held(workspace, "resoconto.pdf") is None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", [demo.REQUESTS, demo.REQUESTS[::-1], (STORY, *demo.REQUESTS[:5])])
def test_the_demo_with_a_workspace_summarises_once_the_seven_are_sent(with_workspace, order, mode):
    client, _ = with_workspace
    assert client.post("/api/mode", json={"conversation": client.get("/api/conversation").json()["id"], "mode": mode})
    shown = [send(client, text) for text in order]
    assert any(e["notice"] for e in client.get("/api/conversation").json()["exchanges"])
    assert_no_restart(shown)


@pytest.mark.parametrize("approve", [False, True])
def test_the_demo_with_a_workspace_still_summarises_and_never_restarts(tmp_path, approve):
    client, _ = on_files(tmp_path, approve)
    texts = (*demo.REQUESTS, demo.MEMORY_REQUEST, demo.DOCUMENT_REQUEST, *FILE_REQUESTS) * 2
    shown = [send(client, text) for text in texts]
    notices = {e["notice"] for e in shown}
    assert any(n and "riassunti" in n for n in notices) and not any(n and "ricominciato" in n for n in notices)
    assert all(e["details"] is None for e in shown if e["request"] != FAILURE)


def test_the_budget_of_the_demo_grows_by_the_tools_of_the_workspace(tmp_path, monkeypatch):
    budgets = []
    monkeypatch.setattr(demo, "LiveConversation", lambda *args, policy, **options: budgets.append(policy.max_tokens))
    demo.demo_live()
    demo.demo_live(workspace=Workspace.for_user("local", root=tmp_path))
    specs = [documents.SPEC, todos.SPEC, *(spec for spec, _ in files.make(Workspace.for_user("local", root=tmp_path)))]
    assert budgets[1] - budgets[0] == sum(map(demo._tool_tokens, specs))


def test_a_task_with_a_plan_goes_on_when_a_summary_took_its_first_steps():
    """A summary within a Run takes its older calls from the messages: what is left says where it is."""
    messages = [
        {"role": "system", "content": "x"},
        {"role": "user", "content": demo.PLAN_REQUEST},
        {"role": "tool", "content": '{"changed": "plan.md", "steps": 3, "done": 1}'},
        {"role": "tool", "content": '{"created": "resoconto-bozza.md"}'},
    ]
    response = demo.DemoProvider(pause=0).complete(messages, [{}])
    assert [call.name for call in response.tool_calls] == ["write_todos", documents.NAME]
