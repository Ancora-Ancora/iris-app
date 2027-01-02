"""The command `python -m iris.web`: in this process, and as a real process that is interrupted."""

import errno
import io
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timezone

import httpx2
import pytest
from fastapi.testclient import TestClient

import iris.web.__main__ as command
from iris import chat
from iris.config import PROJECT_ROOT, ConfigError
from iris.harness import gateway
from iris.harness.database import DatabaseError
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.turn_controller import TurnController
from iris.live_conversation import LiveConversation
from iris.schemas.context import ContextMeasures, ContextPolicy
from iris.schemas.llm import Usage
from iris.schemas.run import AgentRun, StopReason
from iris.web import server
from iris.web.server import create_app, open_socket, parse_port
from iris.workspace.workspace import Workspace
from tests.modes import a_mode, own_folders, write_mode

WAIT = 10  # seconds: the most a test waits for something
NOTE = ("save_note", {"content": "Buy milk"})
PORT_ERROR = "iris: --port must be a whole number from 1024 to 65535\n"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_until(reached, what: str = "nothing came of it"):
    """The first true value of `reached`, asked again and again for at most WAIT seconds."""
    deadline = time.monotonic() + WAIT
    while not (value := reached()):
        assert time.monotonic() < deadline, what() if callable(what) else what
        time.sleep(0.01)
    return value


def ask(client, text: str = "Save it") -> None:
    body = {"conversation": client.get("/api/conversation").json()["id"], "text": text, "keep": False}
    assert client.post("/api/requests", json=body).status_code == 200


def pending_call(client) -> dict:
    """The Pending call, once the page shows one."""
    return wait_until(lambda: client.get("/api/conversation").json()["pending"], "no Pending call")


def decide(client, approve: bool) -> None:
    """The person's answer to the Pending call, sent as the page sends it."""
    found = client.get("/api/conversation").json()
    pending = found["pending"] or pending_call(client)
    body = {"conversation": found["id"], "number": pending["number"], "approve": approve}
    assert client.post("/api/decisions", json=body).status_code == 200


def state_at_rest(client) -> dict:
    """The state once no Run is in progress."""

    def state():
        found = client.get("/api/conversation").json()
        return None if found["working"] else found

    return wait_until(state, "the Run never ended")


# In this process


@pytest.fixture(autouse=True)
def elsewhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no `.env` of the developer


@pytest.fixture
def started(monkeypatch):
    """Run the command with a scripted model, `visit` taking the place of the browser and Ctrl-C."""

    def run(*steps, args=(), visit=lambda client: None, end=None, provider=None):
        served = []

        def serve(live, listener, port, files, workspace, settings):
            served.append(port)
            with listener:
                here = f"http://localhost:{port}"
                app = create_app(live, port, files, workspace, settings)
                visit(TestClient(app, base_url=here, headers={"origin": here}))
            if end is not None:
                raise end

        model = provider or ScriptedProvider(steps or [answer("ok")])
        monkeypatch.setattr(command, "create_provider", lambda settings: model)
        monkeypatch.setattr(command, "serve", serve)
        return command.main(["--port", str(free_port()), *args]), served

    return run


def test_limits_from_the_command_line(started):
    seen = []

    def visit(client):
        ask(client)
        seen.append(state_at_rest(client))

    code, _ = started(calls(NOTE), answer("Saved."), args=["--max-turns", "1"], visit=visit)
    assert code == 0
    [exchange] = seen[0]["exchanges"]
    assert "limite di 1 turno" in exchange["answer"] and len(exchange["steps"]) == 1


# The Mode at the start


def choose(client, mode: str) -> None:
    """The person passes to another Mode in the page."""
    body = {"conversation": client.get("/api/conversation").json()["id"], "mode": mode}
    assert client.post("/api/mode", json=body).status_code == 200


@pytest.fixture
def mode_at_start(started):
    """The name of the Mode a program of the page starts in; then `then` is chosen in it, if given."""

    def run(*args, then=None):
        model = ScriptedProvider([answer("ok")])

        def visit(client):
            ask(client)
            state_at_rest(client)
            if then is not None:
                choose(client, then)

        assert started(provider=model, args=args, visit=visit)[0] == 0
        messages, tools = model.requests[0]
        assert "load_skill" in {tool["name"] for tool in tools}
        [name] = [
            name for name, file in (("personal", "SOUL.md"), ("professional", "SOUL.professional.md"))
            if messages[0]["content"].startswith((PROJECT_ROOT / file).read_text(encoding="utf-8").strip() + "\n\n")
        ]
        return name

    return run


def test_the_configured_mode_and_the_option_that_wins(mode_at_start, monkeypatch):
    assert mode_at_start() == "personal"
    monkeypatch.setenv("IRIS_MODE", "professional")
    assert mode_at_start() == "professional"
    assert mode_at_start("--mode", "personal") == "personal"


def test_the_mode_chosen_in_the_page_holds_when_it_starts_again(mode_at_start, monkeypatch, capsys):
    assert mode_at_start(then="professional") == "personal"
    assert mode_at_start() == "professional"
    monkeypatch.setenv("IRIS_USER", "anna")
    assert mode_at_start() == "personal"  # another Owner
    monkeypatch.delenv("IRIS_USER")
    monkeypatch.setenv("IRIS_MODE", "personal")
    assert mode_at_start() == "personal"  # the configuration wins
    assert "warning" not in capsys.readouterr().err


def test_the_terminal_does_not_follow_the_mode_of_the_page(mode_at_start, monkeypatch, capsys, registry_snapshot):
    mode_at_start(then="professional")
    capsys.readouterr()
    gateway.register_provider("scripted", lambda settings: ScriptedProvider([answer("ok")]))
    monkeypatch.setenv("IRIS_PROVIDER", "scripted")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert chat.main(["--verbose"]) == 0
    assert " mode=personal " in capsys.readouterr().err


@pytest.mark.parametrize("problem", ["no mode is named viaggio: ", "modes/viaggio.toml: other: unknown key"])
def test_a_kept_mode_that_cannot_be_used_gives_a_warning_and_the_default(started, tmp_path, monkeypatch, capsys, problem):
    modes, _ = own_folders(monkeypatch, tmp_path)
    (tmp_path / "soul.md").write_text("I am IRIS.", encoding="utf-8")
    for name in ("personal", "viaggio"):
        write_mode(modes, name, identity=str(tmp_path / "soul.md"))
    started(visit=lambda client: choose(client, "viaggio"))
    capsys.readouterr()
    if "unknown key" in problem:
        (modes / "viaggio.toml").write_text("other = 1", encoding="utf-8")
    else:
        (modes / "viaggio.toml").unlink()
    assert started(args=["--verbose"])[0] == 0
    first, *rest = capsys.readouterr().err.splitlines()
    assert " mode=personal " in first
    [warning] = [line for line in rest if "warning" in line]
    assert warning.startswith("iris: warning: ") and "viaggio" in warning and problem in warning


@pytest.mark.parametrize("how", ["option", "environment"])
def test_an_unknown_mode_is_a_configuration_error(started, monkeypatch, capsys, how):
    if how == "environment":
        monkeypatch.setenv("IRIS_MODE", "nope")
    assert started(args=["--mode", "nope"] if how == "option" else []) == (1, [])
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.splitlines()) == 1
    assert captured.err.startswith("iris: no mode is named nope: ")
    assert not os.path.exists(os.environ["IRIS_DB"])  # refused before any file is made


@pytest.mark.parametrize("end", [None, KeyboardInterrupt()])
def test_effects_at_the_end(started, capsys, end):
    def visit(client):
        ask(client)
        state_at_rest(client)

    handler = signal.getsignal(signal.SIGINT)
    assert started(calls(NOTE), answer("Saved."), visit=visit, end=end)[0] == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "\n[effects, simulated and kept on this computer]\n  note note-3: Buy milk\n"
    assert signal.getsignal(signal.SIGINT) is handler


PDF = ("crea_documento", {"markdown": "# Riepilogo", "formato": "pdf", "nome": "riepilogo"})


@pytest.mark.parametrize("known", [True, False], ids=["effects", "effects not known"])
def test_a_document_created_from_the_page(started, monkeypatch, capsys, known):
    def visit(client):
        ask(client)
        found = state_at_rest(client)
        assert client.post("/api/conversation", json={"conversation": found["id"]}).status_code == 200

    if not known:

        def close(live):
            raise DatabaseError("locked")

        monkeypatch.setattr(LiveConversation, "close", close)
    assert started(calls(PDF), answer("Fatto."), visit=visit, end=KeyboardInterrupt())[0] == 0
    path = Workspace.for_user("local").folder / "riepilogo.pdf"
    before = "" if known else "iris: the effects are not known: locked\n"
    assert capsys.readouterr().err == f"\n{before}[files of the workspace, real files on this computer]\n  {path}: created\n"


@pytest.fixture
def second_interruption(monkeypatch):
    """A Ctrl-C that arrives when the command is about to print the effects."""
    real = command.print_effects

    def interrupted(before, after, **options):
        signal.raise_signal(signal.SIGINT)
        real(before, after, **options)

    monkeypatch.setattr(command, "print_effects", interrupted)


def test_second_interruption_does_not_cut_the_effects(started, capsys, second_interruption):
    assert started(end=KeyboardInterrupt())[0] == 0
    assert capsys.readouterr().err == "\n[no effects]\n"


@pytest.mark.parametrize("step", ["load_settings", "create_provider", "open_mode", "open_socket"])
def test_interrupted_at_start(started, monkeypatch, capsys, second_interruption, step):
    def interrupted(*args, **options):
        raise KeyboardInterrupt

    started()  # puts the scripted model in place
    capsys.readouterr()
    monkeypatch.setattr(command, step, interrupted)
    handler = signal.getsignal(signal.SIGINT)
    assert command.main([]) == 0
    assert capsys.readouterr() == ("", "\n[no effects]\n")
    assert signal.getsignal(signal.SIGINT) is handler


@pytest.mark.parametrize("port", ["80", "1023", "65536", "70000", "molti", "-1", "", "8700.0", "٨٧٠٠", "9" * 5000])
def test_invalid_port(started, capsys, port):
    assert started(args=["--port", port]) == (1, [])
    assert capsys.readouterr() == ("", PORT_ERROR)


def test_an_invalid_port_leaves_no_file_of_the_memory(started):
    assert started(args=["--port", "80"]) == (1, [])
    assert not os.path.exists(os.environ["IRIS_DB"])


def test_valid_ports():
    assert [parse_port(value) for value in (None, "1024", "65535")] == [8700, 1024, 65535]


def test_port_in_use(started, capsys):
    with socket.create_server(("127.0.0.1", 0)) as other:
        port = other.getsockname()[1]
        assert started(args=["--port", str(port)]) == (1, [])
    reason = os.strerror(errno.EADDRINUSE)
    assert capsys.readouterr() == ("", f"iris: port {port} is not available: {reason}\n")


def test_missing_key(monkeypatch, capsys):
    monkeypatch.setattr(command, "serve", lambda *args: pytest.fail("served"))
    assert command.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.splitlines()) == 1
    assert captured.err.startswith("iris: OPENAI_API_KEY is not set")


@pytest.mark.parametrize("args", [["--identity", "missing.md"], ["--budget", "0"], ["--max-turns", "x"]])
def test_start_up_error(started, capsys, args):
    assert started(args=args) == (1, [])
    captured = capsys.readouterr()
    assert captured.err.startswith("iris: ") and len(captured.err.splitlines()) == 1


class NoSignIn(ScriptedProvider):
    """Finds no credentials at the first request, and answers the next ones."""

    def complete(self, messages, tools=None):
        response = super().complete(messages, tools)
        if len(self.requests) == 1:
            raise ConfigError("no sign-in")
        return response


def test_sign_in_missing_at_the_first_request(started, capsys):
    seen = []

    def visit(client):
        for text in ("One", "Two"):
            ask(client, text)
            seen.append(state_at_rest(client)["exchanges"][-1])

    assert started(provider=NoSignIn([answer("ok")]), visit=visit)[0] == 0
    assert "no sign-in" in seen[0]["details"] and seen[1]["answer"] == "ok"
    assert capsys.readouterr().err == "\n[no effects]\n"


def test_warning_about_the_limits(started, capsys):
    assert started(args=["--budget", "3000"])[0] == 0
    assert capsys.readouterr().err.startswith("iris: warning: IRIS_MAX_TOOL_RESULT_TOKENS")


def test_options(capsys):
    with pytest.raises(SystemExit) as exit_info:
        command.main(["--help"])
    assert exit_info.value.code == 0
    assert set(re.findall(r"--[a-z-]+", capsys.readouterr().out)) == {
        "--help", "--mode", "--model", "--identity", "--verbose", "--port",
        "--max-turns", "--max-seconds", "--max-tokens", "--budget",
    }


def test_help_and_readme_say_the_page_asks_before_a_message(capsys):
    with pytest.raises(SystemExit):
        command.main(["--help"])
    told = " ".join(capsys.readouterr().out.split())
    assert "A message is sent, simulated, only after a yes in the page." in told
    assert "A file is replaced or deleted only after one too." in told
    readme = " ".join((PROJECT_ROOT / "README.md").read_text(encoding="utf-8").split())
    for words in (told, readme):
        assert "cannot ask for an approval" not in words
    assert "text of the notes, reminders, messages sent and what was written in the memory" in readme


# What standard error gets from several threads


class Writes:
    """A standard error that keeps each write apart, as another thread could come in between."""

    def __init__(self):
        self.texts = []

    def write(self, text):
        if text:
            self.texts.append(text)
        return len(text)

    def flush(self):
        pass


def test_each_record_is_one_write(monkeypatch):
    now = datetime.now(timezone.utc)
    run = AgentRun("run-1", [], "ANSWER", StopReason.COMPLETED, Usage(10, 5), now, now)
    err = Writes()
    monkeypatch.setattr(sys, "stderr", err)
    report = command._Report()
    report.run_ended(run, ContextMeasures())
    before = {"notes": [], "reminders": [], "messages": []}
    report.end(before, {**before, "notes": [{"id": "note-3", "content": "Buy milk"}]})
    report.run_ended(run, ContextMeasures())  # its thread was late: the effects close the output
    assert len(err.texts) == 2
    assert re.fullmatch(r"stop: completed\n\[context: .*\]\n", err.texts[0])
    assert err.texts[1] == "\n[effects, simulated and kept on this computer]\n  note note-3: Buy milk\n"


# The socket


def test_only_the_loopback_address():
    with open_socket(free_port()) as listener:
        address, port = listener.getsockname()
        assert address == "127.0.0.1"
        socket.create_connection((address, port), WAIT).close()
        if sys.platform == "linux":  # where all of 127.0.0.0/8 is this computer
            with pytest.raises(ConnectionRefusedError):
                socket.create_connection(("127.0.0.2", port), WAIT)


# As a real process

CHILD = textwrap.dedent(
    """
    import runpy, signal, sys, threading
    import iris.harness.gateway as gateway
    import iris.web.server as server
    from iris.harness.gateway import LLMProvider, ProviderError
    from iris.harness.scripted import answer, calls

    class Model(LLMProvider):
        def complete(self, messages, tools=None):
            with open("requests.txt", "a") as seen:
                seen.write(messages[-1]["role"] + "\\n")
            fails = [m for m in messages if "DOWN" in m["content"]]
            if fails and (tools is None or "AT ONCE" in messages[-1]["content"]):
                raise ProviderError("MARKER " + messages[-1]["content"])
            if "MESSAGE" in messages[-1]["content"]:
                return calls(("send_message", {"to": "Marta", "text": "Hello"}))
            if messages[-1]["role"] == "tool":
                return answer("ANSWER")
            if "WAIT" in messages[-1]["content"]:
                print("ASKED", flush=True)
                threading.Event().wait()
            return calls(("save_note", {"content": "Buy milk"}))

    if "--interrupt-when-restored" in sys.argv:
        sys.argv.remove("--interrupt-when-restored")
        real = signal.signal
        def restored(number, handler):
            before = real(number, handler)
            if handler is signal.default_int_handler:
                signal.raise_signal(number)
            return before
        signal.signal = restored
    if "--broken" in sys.argv:
        sys.argv.remove("--broken")
        def broken(*args, **options):
            raise ValueError("".join(["SEC", "RET"]))
        server.page = broken
    gateway.create_provider = lambda settings: Model()
    runpy.run_module("iris.web", run_name="__main__", alter_sys=True)
    """
)


class Child:
    """The command in a process of its own; whatever happens it ends with the test."""

    def __init__(self, tmp_path, *args, program=("-c", CHILD), stdin=None, **environment):
        self.port = free_port()
        self.here = f"http://localhost:{self.port}"
        self._err = tmp_path / "stderr.txt"
        with self._err.open("wb") as err:
            self.process = subprocess.Popen(
                [sys.executable, *program, "--port", str(self.port), *args],
                stdin=stdin, stdout=subprocess.PIPE, stderr=err, text=True, cwd=tmp_path,
                env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT), **environment},
            )
        self._guard = threading.Timer(3 * WAIT, self.process.kill)  # a reader never waits for ever
        self._guard.start()
        self.client = httpx2.Client(
            base_url=self.here, headers={"origin": self.here}, trust_env=False, timeout=WAIT
        )

    def line(self) -> str:
        return self.process.stdout.readline()

    def err(self) -> str:
        return self._err.read_text(encoding="utf-8")

    def interrupt(self) -> None:
        self.process.send_signal(signal.SIGINT)

    def wait(self, seconds: float = 5) -> int:
        return self.process.wait(timeout=seconds)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self._guard.cancel()
        self.client.close()
        self.process.kill()
        self.process.wait()
        self.process.stdout.close()


def test_address_printed_and_page_there(tmp_path):
    with Child(tmp_path) as child:
        assert child.line() == f"{child.here}\n"
        assert "<title>IRIS</title>" in child.client.get("/").text
        ask(child.client)
        state_at_rest(child.client)
        assert child.err() == ""  # quiet by default
        child.interrupt()
        assert child.wait() == 0
        assert child.line() == ""
        assert child.err() == "\n[effects, simulated and kept on this computer]\n  note note-3: Buy milk\n"


def test_started_again_on_the_same_port(tmp_path):
    """The connections of the page just closed do not keep the port busy."""
    with Child(tmp_path) as child:
        child.line()
        child.client.get("/")
        child.interrupt()
        assert child.wait() == 0
        open_socket(child.port).close()


def test_verbose(tmp_path):
    with Child(tmp_path, "--verbose") as child:
        child.line()
        ask(child.client, "REQUEST")
        wait_until(lambda: "compactions" in child.err(), child.err)
        child.interrupt()
        assert child.wait() == 0
        err = child.err()
    assert err.startswith("[provider=openai model=gpt-6-luna mode=personal identity=SOUL.md]\n")
    assert "[call 1/1: save_note done]\n" in err
    assert "stop: completed\n[context: 2 requests, " in err
    assert "REQUEST" not in err and "ANSWER" not in err


@pytest.mark.parametrize("options", [[], ["--verbose"]])
@pytest.mark.parametrize(
    "requests, stop",
    [
        (["DOWN AT ONCE"], "error"),
        (["DOWN, MESSAGE"], "denied"),
        (["DOWN" + " blah" * 300] * 8, "completed"),  # no summary can be had
    ],
    ids=["request", "final request after a denial", "summary"],
)
def test_error_text_of_the_provider_is_never_printed(tmp_path, options, requests, stop):
    with Child(tmp_path, "--budget", "7600", *options, IRIS_MAX_TOOL_RESULT_TOKENS="1000") as child:
        child.line()
        for text in requests:
            ask(child.client, text)
            if "MESSAGE" in text:
                decide(child.client, approve=False)
            state = state_at_rest(child.client)
        if options:
            wait_until(lambda: child.err().count("compactions,") == len(requests), child.err)
        child.interrupt()
        assert child.wait() == 0
        err = child.err()
    assert "MARKER" not in err and "DOWN" not in err
    assert [line for line in err.splitlines() if line.startswith("stop:")] == (
        [f"stop: {stop}"] * len(requests) if options else []
    )
    if len(requests) > 1:
        assert "[the conversation was not summarised: the model call failed (ProviderError)]\n" in err
    elif not options:
        assert err == "\n[no effects]\n"
    if stop == "error":
        assert state["exchanges"][0]["details"].startswith("MARKER")  # only the page tells it


def test_verbose_tells_the_limits_and_the_budget(started, capsys):
    def visit(client):
        ask(client)
        state_at_rest(client)

    def stop(*args):
        started(calls(NOTE), answer("x"), args=["--verbose", *args], visit=visit)
        return [line for line in capsys.readouterr().err.splitlines() if line.startswith("stop:")]

    assert stop("--max-turns", "1") == ["stop: max_turns (limit of 1 turns)"]
    [line] = stop("--budget", "100")
    assert re.fullmatch(r"stop: error \(context budget of 100 tokens exceeded: .*\)", line)


def test_fault_met_by_the_loop_stays_visible(started, monkeypatch, caplog):
    def broken(self, conversation, turn):
        raise KeyError("x")

    monkeypatch.setattr(LiveConversation, "_add_turn", broken)

    def visit(client):
        ask(client)
        state_at_rest(client)

    logger = logging.getLogger("iris.harness.loop")
    before = list(logger.filters)
    started(calls(NOTE), answer("Saved."), visit=visit)
    assert "on_turn callback failed" in caplog.messages
    assert logger.filters == before


@pytest.mark.parametrize("times", [1, 2, 50])
def test_interrupted_while_the_model_does_not_answer(tmp_path, times):
    with Child(tmp_path) as child:
        child.line()
        ask(child.client, "WAIT")
        assert child.line() == "ASKED\n"
        asked = threading.Event()

        def keep_asking():
            with httpx2.Client(base_url=child.here, trust_env=False, timeout=WAIT) as page:
                try:
                    while page.get("/api/conversation").json()["working"]:
                        asked.set()
                except httpx2.TransportError:
                    pass  # the server ended

        page = threading.Thread(target=keep_asking)
        page.start()
        assert asked.wait(WAIT)
        for _ in range(times):
            child.interrupt()
            time.sleep(0.005)  # else the system merges them into one
        code = child.wait()
        page.join(WAIT)
        assert (code, child.err()) == (0, "\n[no effects]\n")
        assert not page.is_alive()


def test_interrupted_while_a_call_waits_for_the_person(tmp_path):
    """The Pending call is denied, nothing is sent and the model is not asked again."""
    with Child(tmp_path, stdin=subprocess.DEVNULL) as child:
        child.line()
        ask(child.client, "MESSAGE")
        pending_call(child.client)
        started = time.monotonic()
        child.interrupt()
        assert child.wait(5) == 0
        assert time.monotonic() - started < 5
        assert child.err() == "\n[no effects]\n"
        assert "Traceback" not in child.err()
    assert (tmp_path / "requests.txt").read_text().splitlines() == ["user"]  # the one that asked


def test_standard_input_is_not_read_while_a_call_waits(tmp_path):
    """An `s` waits on standard input, kept open: were it read, it would approve."""
    with Child(tmp_path, stdin=subprocess.PIPE) as child:
        child.line()
        child.process.stdin.write("s\ny\n")
        child.process.stdin.flush()
        ask(child.client, "MESSAGE")
        pending_call(child.client)
        time.sleep(0.5)
        assert child.client.get("/api/conversation").json()["pending"] is not None
        decide(child.client, approve=False)
        state = state_at_rest(child.client)
        assert [m["outcome"] for m in state["exchanges"][0]["asked"]] == ["denied"]
        child.interrupt()
        assert (child.wait(5), child.err()) == (0, "\n[no effects]\n")
        child.process.stdin.close()


def test_interruptions_until_the_process_is_gone(tmp_path):
    """The real module, with nothing replaced: no moment of the end lets an interruption through."""
    with Child(tmp_path, program=("-m", "iris.web"), OPENAI_API_KEY="unused") as child:
        assert child.line() == f"{child.here}\n"
        deadline = time.monotonic() + 5
        while child.process.poll() is None and time.monotonic() < deadline:
            child.interrupt()
            time.sleep(0.001)
        assert (child.wait(), child.err()) == (0, "\n[no effects]\n")


def test_process_never_takes_interruptions_back(tmp_path):
    """Handing SIGINT back before the process is gone would leave a moment for a stack trace."""
    with Child(tmp_path, "--interrupt-when-restored") as child:
        child.line()
        child.interrupt()
        assert (child.wait(), child.err()) == (0, "\n[no effects]\n")


def test_closed_output_ends_the_command(tmp_path):
    """Nobody can read the address, e.g. `| true`: the end is the one of the chat."""
    with Child(tmp_path) as child:
        child.process.stdout.close()  # long before the command has started
        assert (child.wait(WAIT), child.err()) == (0, "\n[no effects]\n")


def test_interrupted_with_a_request_half_sent(tmp_path):
    """The server gives up waiting for it, and says nothing about it."""
    with Child(tmp_path) as child:
        child.line()
        with socket.create_connection(("127.0.0.1", child.port), WAIT) as half:
            head = f"POST /api/requests HTTP/1.1\r\nHost: localhost:{child.port}\r\n"
            half.sendall(f"{head}Origin: {child.here}\r\nContent-Length: 10\r\n\r\n{{".encode())
            child.client.get("/")  # by now the other one has been taken in charge
            child.interrupt()
            assert child.wait() == 0
        assert child.err() == "\n[no effects]\n"


def test_nothing_about_a_request_for_a_websocket(tmp_path):
    with Child(tmp_path) as child:
        child.line()
        upgrade = {"connection": "upgrade", "upgrade": "websocket"}
        assert child.client.get("/", headers=upgrade).status_code == 200
        child.interrupt()
        assert child.wait() == 0
        assert child.err() == "\n[no effects]\n"


def test_fault_of_the_server_is_told_without_its_text(tmp_path):
    with Child(tmp_path, "--broken") as child:
        child.line()
        assert child.client.get("/api/conversation").status_code == 500
        assert httpx2.get(child.here, trust_env=False, timeout=WAIT).status_code == 200
        child.interrupt()
        assert child.wait() == 0
        err = child.err()
    assert "Exception in ASGI application" in err and "ValueError" in err and "broken" in err
    assert "SECRET" not in err


def test_log_of_the_server_is_left_as_it_was(tmp_path):
    """`serve` in this process, ended by a real SIGINT while it serves."""
    logger = logging.getLogger("uvicorn.error")
    before = list(logger.filters)
    live = LiveConversation(
        ScriptedProvider([answer("ok")]), a_mode("You are IRIS."), policy=ContextPolicy(), controller=TurnController()
    )
    port = free_port()
    handler = signal.getsignal(signal.SIGINT)

    def interrupt():
        with httpx2.Client(trust_env=False, timeout=WAIT) as client:
            client.get(f"http://localhost:{port}/")
        os.kill(os.getpid(), signal.SIGINT)

    visitor = threading.Thread(target=interrupt)
    try:
        listener = open_socket(port)
        visitor.start()
        server.serve(live, listener, port)
        visitor.join(WAIT)
    finally:
        signal.signal(signal.SIGINT, handler)
    assert logger.filters == before
    assert listener.fileno() == -1  # closed
