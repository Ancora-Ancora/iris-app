"""/save, /saved and --resume: a Conversation of the chat taken up again by another program."""

import io

import pytest

from iris import chat, demo_memoria
from iris.config import load_settings
from iris.exchange import read_exchanges
from iris.harness import gateway
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.kept import open_kept
from iris.modes import open_mode
from tests.modes import own_folders, write_mode

NOTE = ("save_note", {"content": "Latte"})


@pytest.fixture
def talk(monkeypatch, registry_snapshot, capsys):
    def run(lines, *steps, options=(), provider=None):
        provider = provider or ScriptedProvider(steps or [answer("ok")])
        gateway.register_provider("scripted", lambda settings: provider)
        monkeypatch.setenv("IRIS_PROVIDER", "scripted")
        monkeypatch.setattr("sys.stdin", io.StringIO("".join(f"{line}\n" for line in lines)))
        code = chat.main(list(options))
        return code, provider, capsys.readouterr().err

    return run


def kept():
    return open_kept(load_settings())


def test_saved_and_resumed_by_another_program(talk):
    code, _, err = talk(["!Il codice è 4471", "Salva latte", "/save cena"], answer("Ok."), calls(NOTE), answer("Fatto."))
    assert code == 0 and "[saved as cena" in err
    code, provider, err = talk(["Che codice era?", "/save"], answer("4471"), options=["--resume", "cena"])
    contents = [m["content"] for m in provider.requests[0][0]]
    assert code == 0 and "[resumed cena]" in err and "[saved as cena" in err
    assert any(c.endswith("Il codice è 4471") for c in contents) and "Fatto." in contents
    assert contents[-1].endswith("Che codice era?")
    found = kept().states.read("cena")
    assert found.title == "Il codice è 4471" and len(kept().states.saved()) == 1
    exchanges = read_exchanges(found.record)
    assert [(e.request, e.protected) for e in exchanges] == [
        ("Il codice è 4471", True), ("Salva latte", False), ("Che codice era?", False),
    ]  # fmt: skip
    assert exchanges[1].turns[0].proposed_calls[0].name == "save_note" and exchanges[2].run.final_message == "4471"


def test_not_asked_not_saved(talk):
    talk(["Ciao"])
    assert "no saved conversations" in talk(["/saved"])[2]


def test_list_of_the_saved_ones(talk):
    talk(["Uno", "/save a"]), talk(["Due", "/save b c"])
    _, provider, err = talk(["/saved"])
    assert err.index("b c: Due") < err.index("a: Uno") and provider.requests == []


def test_name_of_another_conversation(talk):
    talk(["Uno", "/save cena"])
    before = kept().states.load("cena")
    assert "another conversation is saved as cena" in talk(["Due", "/save cena"])[2]
    assert kept().states.load("cena") == before


@pytest.mark.parametrize("lines,why", [
    (["Ciao", "/save"], "write /save and a name"),
    (["/save cena"], "the conversation is empty"),
    (["Ciao", "/save " + "x" * 81], "from 1 to 80"),
])  # fmt: skip
def test_not_saved(talk, lines, why):
    code, _, err = talk(lines)
    assert code == 0 and why in err and kept().states.saved() == []


def test_unknown_name_to_resume(talk):
    code, provider, err = talk(["Ciao"], options=["--resume", "niente"])
    assert (code, err) == (1, "iris: no conversation is saved as niente\n") and provider.requests == []


def test_a_message_that_only_begins_like_a_command(talk):
    _, provider, _ = talk(["/saveme please"])
    assert len(provider.requests) == 1


def test_unknown_command_names_the_known_ones(talk):
    assert "/save name, /saved" in talk(["/aiuto"])[2]


def test_demo_of_the_resume(capsys):
    assert demo_memoria.main(["ripresa"]) == 0
    out = capsys.readouterr().out
    again, new = out.split("=== the program starts again")[1].split("=== a new Conversation")
    assert "Che codice ha il magazzino?" in again and "the code is 4471" in again
    assert "messages: none" in new and "unknown archive reference arc-1" in new


def test_back_to_a_name_of_its_own(talk):
    err = talk(["Uno", "/save a", "/save b", "Due", "/save a"])[2]
    assert err.count("[saved as a") == 2 and len(kept().states.load("a").messages) == 4


def test_changed_by_another_program(talk):
    talk(["Uno", "/save a"])
    states = kept().states
    saved = states.read("a")

    class Meanwhile(ScriptedProvider):
        def complete(self, messages, tools=None):
            states.write(saved, saved.state.updated_at)
            return super().complete(messages, tools)

    err = talk(["Due", "/save", "/save b"], provider=Meanwhile([answer("ok")]), options=["--resume", "a"])[2]
    assert "a was changed by another program" in err and "[saved as b" in err
    assert len(states.load("a").messages) == 2 and len(states.load("b").messages) == 4


def test_saved_in_one_mode_and_resumed_in_another(talk):
    talk(["Mi chiamo Ada", "/save casa"], answer("Ciao Ada."), options=["--mode", "personal"])
    code, provider, _ = talk(
        ["Come mi chiamo?", "/save"], answer("Ada."), options=["--resume", "casa", "--mode", "professional"]
    )
    system, *rest = [m["content"] for m in provider.requests[0][0]]
    settings = load_settings()
    assert code == 0 and system == open_mode(settings, "professional").prompt
    assert not any(open_mode(settings, "personal").prompt in c for c in rest)
    assert rest[0].endswith("Mi chiamo Ada") and "Ciao Ada." in rest and rest[-1].endswith("Come mi chiamo?")
    assert [e.mode for e in read_exchanges(kept().states.read("casa").record)] == ["personal", "professional"]


def test_a_message_sent_is_still_there_in_a_mode_that_cannot_send(talk, monkeypatch, tmp_path):
    modes, _ = own_folders(monkeypatch, tmp_path)
    identity = tmp_path / "soul.md"
    identity.write_text("Sono IRIS.\n", encoding="utf-8")
    write_mode(modes, "sender", identity=str(identity), tools=["send_message"])
    write_mode(modes, "mute", identity=str(identity), tools=["save_note"])
    monkeypatch.setattr(chat, "ask_on_terminal", lambda description: True)
    monkeypatch.setenv("IRIS_KEEP_RECENT", "0")
    monkeypatch.setenv("IRIS_COMPACT_THRESHOLD", "0.005")
    send = calls(("send_message", {"to": "Marta", "text": "Arrivo alle 6"}))
    long = " bla" * 300
    talk(
        ["Scrivi a Marta che arrivo alle 6", f"Parliamo{long}", "/save marta"],
        send, answer("Inviato."), answer(f"Volentieri{long}"),
        options=["--mode", "sender", "--budget", "100000"],
    )  # fmt: skip
    sent = read_exchanges(kept().states.read("marta").record)[0].turns[0]
    assert sent.results[0].error is None
    code, provider, _ = talk(
        ["E poi?"], answer("Hanno chiacchierato."), answer("Niente."),
        options=["--resume", "marta", "--mode", "mute", "--budget", "100000"],
    )  # fmt: skip
    messages, tools = provider.requests[-1]
    assert code == 0 and len(provider.requests) == 2  # the summary, then the request
    assert any(str(m["content"]).startswith("[summary of") for m in messages)
    assert "send_message" not in [t["name"] for t in tools]
    call = next(m for m in messages if m.get("tool_calls"))
    assert call["tool_calls"] == sent.proposed_calls
    assert messages[messages.index(call) + 1]["content"] == sent.results[0].content
