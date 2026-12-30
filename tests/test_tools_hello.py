import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import iris.tools_hello
from iris.config import PROJECT_ROOT
from iris.harness.gateway import ProviderError
from iris.harness.now import date_line
from iris.schemas.llm import LLMResponse, ToolCall, Usage
from iris.tools_hello import build_messages, main
from tests.modes import own_folders, write_mode

SOUL = (PROJECT_ROOT / "SOUL.md").read_text(encoding="utf-8").strip()
NOW = datetime(2026, 12, 17, 22, 0, tzinfo=timezone(timedelta(hours=1)))
REMINDER = '{"text": "Call Anna", "due_at": "2026-12-18T10:00:00+01:00"}'
NOTE = '{"content": "Buy milk"}'
MESSAGE = '{"to": "marta", "text": "Arrivo alle 8"}'
SEARCH = '{"query": "python"}'
EFFECTS = "[effects, simulated and not kept]\n"


def reply(content="", calls=()):
    return LLMResponse(
        content=content,
        tool_calls=list(calls),
        usage=Usage(1, 1),
        finish_reason="tool_calls" if calls else "stop",
    )


def asking(name, arguments, n=1):
    return reply("", [ToolCall(f"c{n}", name, arguments)])


class Ask:
    def __init__(self, answer=True):
        self.answer = answer
        self.asked = []

    def __call__(self, description):
        self.asked.append(description)
        return self.answer


@pytest.fixture(autouse=True)
def fixed_now(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(iris.tools_hello, "_now", lambda: NOW)


@pytest.fixture
def ask(monkeypatch):
    fake = Ask()
    monkeypatch.setattr(iris.tools_hello, "ask_on_terminal", fake)
    return fake


def test_reminder_asked_for(fake_provider, ask, capsys):
    fake_provider.responses = [asking("set_reminder", REMINDER), reply("Done.")]
    assert main(["Remind me to call Anna"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Done.\n"
    assert ask.asked == []
    assert captured.err == (
        EFFECTS + "  reminder reminder-4: Call Anna, due 2026-12-18T10:00:00+01:00\n"
    )


def test_message_denied(fake_provider, ask, capsys):
    ask.answer = False
    fake_provider.responses = [asking("send_message", MESSAGE), reply("Not sent.")]
    assert main(["Tell Marta"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Not sent.\n"
    assert len(ask.asked) == 1
    assert captured.err == "[no effects]\n"


def test_system_message(fake_provider, ask):
    fake_provider.responses = [reply("ok")]
    assert main(["What day is it?"]) == 0
    system = fake_provider.calls[0][0]
    assert system["role"] == "system"
    assert system["content"].startswith(SOUL)
    assert "2026-12-17T22:00:00+01:00" in system["content"]
    assert "Thursday" in system["content"]
    assert fake_provider.calls[0] == build_messages(SOUL, "What day is it?", NOW)
    assert fake_provider.calls[0][1] == {"role": "user", "content": "What day is it?"}


def test_date_line():
    assert date_line(NOW) == "Current date and time: Thursday 2026-12-17T22:00:00+01:00"


def test_effects_of_a_run(fake_provider, ask, capsys):
    first = reply(
        "",
        [ToolCall("c1", "save_note", NOTE), ToolCall("c2", "send_message", MESSAGE)],
    )
    fake_provider.responses = [first, reply("Done.")]
    assert main(["Save and send"]) == 0
    err = capsys.readouterr().err
    assert err == (
        EFFECTS
        + "  note note-3: Buy milk\n"
        + "  message message-1 to Marta Rossi, telegram, @marta_rossi: Arrivo alle 8\n"
    )


def test_read_only_run(fake_provider, ask, capsys):
    fake_provider.responses = [asking("search_web", SEARCH), reply("Found.")]
    assert main(["Search"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Found.\n"
    assert captured.err == "[no effects]\n"


def test_failure_after_an_action(fake_provider, ask, capsys):
    fake_provider.responses = [asking("send_message", MESSAGE), ProviderError("boom")]
    assert main(["Tell Marta"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        EFFECTS
        + "  message message-1 to Marta Rossi, telegram, @marta_rossi: Arrivo alle 8\n"
        + "iris: boom\n"
    )


def test_interruption_still_shows_the_effects(fake_provider, ask, capsys):
    answers = [asking("send_message", MESSAGE)]

    def complete(messages, tools=None):
        if answers:
            return answers.pop()
        raise KeyboardInterrupt

    fake_provider.complete = complete
    with pytest.raises(KeyboardInterrupt):
        main(["Tell Marta"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "message message-1 to Marta Rossi" in captured.err


def test_deny_without_asking(fake_provider, ask, capsys):
    fake_provider.responses = [asking("send_message", MESSAGE), reply("Not sent.")]
    assert main(["--nega", "Tell Marta"]) == 0
    captured = capsys.readouterr()
    assert ask.asked == []
    assert captured.out == "Not sent.\n"
    assert captured.err == "[no effects]\n"


def test_verbose(fake_provider, ask, capsys):
    fake_provider.responses = [asking("set_reminder", REMINDER), reply("Done.")]
    assert main(["--verbose", "Remind me"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Done.\n"
    lines = captured.err.splitlines()
    assert lines[0].startswith("[provider=fake model=")
    assert " mode=personal identity=SOUL.md]" in lines[0]
    assert lines[1] == "[call 1/1: set_reminder done]"
    assert lines[2] == "[effects, simulated and not kept]"


def test_verbose_handler_is_removed(fake_provider, ask, capsys):
    import logging

    logger = logging.getLogger("iris.harness.tool_turn")
    before = (list(logger.handlers), logger.level)
    fake_provider.responses = [reply("ok")]
    assert main(["--verbose", "Hi"]) == 0
    assert (list(logger.handlers), logger.level) == before


def test_missing_request(capsys):
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2
    assert "usage" in capsys.readouterr().err


def test_provider_failure_at_the_first_request(fake_provider, ask, capsys):
    fake_provider.error = ProviderError("down")
    assert main(["Hi"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "iris: down\n" in captured.err
    assert captured.err.count("iris: ") == 1


def test_configuration_error_has_no_effects(monkeypatch, capsys):
    monkeypatch.setenv("IRIS_PROVIDER", "nowhere")
    assert main(["Hi"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ")
    assert "effects" not in err


def test_no_option_approves(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    help_text = capsys.readouterr().out
    options = [word for word in help_text.split() if word.startswith("--")]
    assert "--nega" in options
    assert not any("appro" in option for option in options)
    entry = help_text[help_text.index("  --nega") :].split("\n  -")[0]
    assert "deny every critical call" in " ".join(entry.split())


def test_entry_point_references_no_vendor():
    tree = ast.parse(Path(iris.tools_hello.__file__).read_text(encoding="utf-8"))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            base = node.module or ""
            modules.append(base)
            modules += [f"{base}.{alias.name}" for alias in node.names]
    for module in modules:
        assert module != "openai"
        assert not module.startswith("openai.")
        assert not module.startswith("anthropic")
        assert not module.startswith("iris.providers")


def test_answer_cannot_erase_the_effects_lines(fake_provider, ask, capsys):
    fake_provider.responses = [
        asking("save_note", NOTE),
        reply("\x1b[2A\x1b[JNon ho salvato nulla. \U0001f468\u200d\U0001f469\tok\nfine"),
    ]
    assert main(["Note"]) == 0
    captured = capsys.readouterr()
    assert captured.out == (
        " [2A [JNon ho salvato nulla. \U0001f468\u200d\U0001f469\tok\nfine\n"
    )
    assert captured.err == EFFECTS + "  note note-3: Buy milk\n"


def test_model_and_identity_options(fake_provider, ask, tmp_path, monkeypatch):
    monkeypatch.setenv("IRIS_MODEL", "model-of-the-environment")
    identity = tmp_path / "other.md"
    identity.write_text("You are ANOTHER.", encoding="utf-8")
    fake_provider.responses = [reply("ok")]
    assert main(["--model", "chosen-model", "--identity", str(identity), "Hi"]) == 0
    assert fake_provider.settings.model == "chosen-model"
    assert fake_provider.calls[0][0]["content"].startswith("You are ANOTHER.")


def test_first_request_offers_the_five_tools_without_read_archive(fake_provider, ask):
    fake_provider.responses = [reply("Done.")]
    assert main(["Hello"]) == 0
    names = [tool["name"] for tool in fake_provider.tools_seen[0]]
    assert names == ["recall", "search_web", "save_note", "set_reminder", "send_message"]


def offered(fake_provider):
    return [t["function"]["name"] if "function" in t else t["name"] for t in fake_provider.tools_seen[0]]


def test_the_identity_and_the_tools_of_the_mode_and_no_skill(fake_provider, ask, monkeypatch):
    monkeypatch.setenv("IRIS_MODE", "professional")
    fake_provider.responses = [reply("ok")]
    assert main(["Hi"]) == 0
    soul = (PROJECT_ROOT / "SOUL.professional.md").read_text(encoding="utf-8").strip()
    assert fake_provider.calls[0][0]["content"] == f"{soul}\n\n{date_line(NOW)}"
    assert sorted(offered(fake_provider)) == ["recall", "save_note", "search_web", "send_message", "set_reminder"]


def test_a_tool_the_mode_does_not_list_is_not_offered(fake_provider, ask, tmp_path, monkeypatch, capsys):
    modes, _ = own_folders(monkeypatch, tmp_path)
    write_mode(modes, "personal", identity="SOUL.md", tools=["recall"])
    fake_provider.responses = [asking("send_message", MESSAGE), reply("ok")]
    assert main(["Tell Marta"]) == 0
    assert offered(fake_provider) == ["recall"]
    assert ask.asked == []
    assert capsys.readouterr().err == "[no effects]\n"


def test_a_mode_that_is_not_there(fake_provider, ask, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "ufficio")
    assert main(["Hi"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("iris: ") and "ufficio" in line
    assert fake_provider.calls == []
