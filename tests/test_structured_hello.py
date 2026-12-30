import ast
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import iris.structured_hello
from iris.config import PROJECT_ROOT
from iris.harness.gateway import ProviderError
from iris.harness.output_parser import parse, schema_instructions
from iris.schemas.domain import AgentResponse
from iris.schemas.llm import LLMResponse, Usage
from iris.structured_hello import _now, build_messages, main
from tests.examples import VALID
from tests.fakes import FakeProvider

FIXTURES = Path(__file__).parent / "fixtures"
SOUL = (PROJECT_ROOT / "SOUL.md").read_text(encoding="utf-8").strip()
GOOD = json.dumps(VALID[AgentResponse], ensure_ascii=False)
BAD = '{"message": "a"}'
NOW = datetime(2026, 12, 15, 22, 0, tzinfo=timezone(timedelta(hours=1)))


def reply(text):
    return LLMResponse(content=text, tool_calls=[], usage=Usage(12, 5), finish_reason="stop")


@pytest.fixture(autouse=True)
def in_empty_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(iris.structured_hello, "_now", lambda: NOW)


def test_answer_printed(fake_provider, capsys):
    fake_provider.responses = [reply(GOOD)]
    assert main(["Ricordami di chiamare Marta domani alle 10"]) == 0
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1
    assert json.loads(captured.out) == VALID[AgentResponse]
    assert "è" in captured.out
    assert captured.err == ""


def test_corrected_answer(fake_provider, capsys):
    fake_provider.responses = [reply(BAD), reply(GOOD)]
    assert main(["Ricordami di chiamare Marta"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == VALID[AgentResponse]
    assert len(captured.out.splitlines()) == 1
    assert len(fake_provider.calls) == 2


def test_messages():
    messages = build_messages(SOUL, "Che giorno è?", NOW)
    assert len(messages) == 2
    system = messages[0]
    assert system["role"] == "system"
    assert system["content"].startswith(SOUL)
    assert schema_instructions(AgentResponse) in system["content"]
    assert "2026-12-15T22:00:00+01:00" in system["content"]
    assert "Tuesday" in system["content"]
    assert messages[1] == {"role": "user", "content": "Che giorno è?"}


@pytest.mark.parametrize(("day", "weekday"), [
    (14, "Monday"), (15, "Tuesday"), (16, "Wednesday"), (17, "Thursday"),
    (18, "Friday"), (19, "Saturday"), (20, "Sunday"),
])
def test_weekday(day, weekday):
    system = build_messages(SOUL, "Ciao", NOW.replace(day=day))[0]["content"]
    assert f"{weekday} 2026-12-{day}T22:00:00+01:00" in system


def test_messages_sent_to_the_provider(fake_provider):
    fake_provider.responses = [reply(GOOD)]
    assert main(["Chiama", "Marta"]) == 0
    assert fake_provider.calls[0] == build_messages(SOUL, "Chiama Marta", NOW)


def test_now_has_an_offset(monkeypatch):
    monkeypatch.undo()
    assert _now().utcoffset() is not None
    assert _now().microsecond == 0


def test_max_attempts(fake_provider):
    fake_provider.responses = [reply(BAD)]
    assert main(["--max-attempts", "3", "Ciao"]) == 1
    assert len(fake_provider.calls) == 3


@pytest.mark.parametrize("value", ["0", "-1", "due"])
def test_invalid_max_attempts(value, fake_provider, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--max-attempts", value, "Ciao"])
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err
    assert fake_provider.calls == []


def test_exhausted(fake_provider, capsys):
    fake_provider.responses = [reply(BAD)]
    assert main(["Ciao"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1
    last_error = parse(BAD, AgentResponse)[1]
    assert lines[0] == (
        f"iris: no valid AgentResponse after 2 attempts (tokens in=24 out=10): {last_error}"
    )


def test_refused_answer_names_the_finish_reason(fake_provider, capsys):
    refused = LLMResponse(content=BAD, tool_calls=[], usage=Usage(12, 5), finish_reason="content_filter")
    fake_provider.responses = [refused]
    assert main(["Ciao"]) == 1
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("iris: ") and "finish=content_filter)" in lines[0]


def test_verbose(fake_provider, capsys):
    parser_logger = logging.getLogger("iris.harness.output_parser")
    handlers, level = list(parser_logger.handlers), parser_logger.level
    expected = [
        "[provider=fake model=gpt-6-luna mode=personal identity=SOUL.md]",
        "[attempt 1/2: invalid, tokens in=12 out=5, finish=stop]",
        "[attempt 2/2: valid, tokens in=12 out=5, finish=stop]",
    ]
    for _ in range(2):
        fake_provider.calls.clear()
        fake_provider.responses = [reply(BAD), reply(GOOD)]
        assert main(["--verbose", "Ciao"]) == 0
        captured = capsys.readouterr()
        assert captured.err.splitlines() == expected
        assert json.loads(captured.out) == VALID[AgentResponse]
        assert parser_logger.handlers == handlers
        assert parser_logger.level == level


def test_overrides(fake_provider):
    fake_provider.responses = [reply(GOOD)]
    path = FIXTURES / "identity_b.md"
    assert main(["--model", "gpt-6.1-sol", "--identity", str(path), "Ciao"]) == 0
    assert fake_provider.settings.model == "gpt-6.1-sol"
    content = fake_provider.calls[0][0]["content"]
    assert content.startswith(path.read_text(encoding="utf-8").strip())


def _one_line_error(capsys):
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("iris: ")
    assert len(captured.err.strip().splitlines()) == 1
    assert "Traceback" not in captured.err


def test_errors_are_one_line(fake_provider, monkeypatch, capsys):
    fake_provider.error = ProviderError("boom")
    assert main(["Ciao"]) == 1
    _one_line_error(capsys)

    monkeypatch.setenv("IRIS_PROVIDER", "nope")
    assert main(["Ciao"]) == 1
    _one_line_error(capsys)

    monkeypatch.setenv("IRIS_PROVIDER", "fake")
    assert main(["--identity", "missing.md", "Ciao"]) == 1
    _one_line_error(capsys)


def test_multi_line_provider_error_is_one_line(fake_provider, capsys):
    fake_provider.error = ProviderError("<html>\r\n<h1>502 Bad Gateway</h1>\n\x1b[31m</html>")
    assert main(["Ciao"]) == 1
    assert capsys.readouterr().err == "iris: <html> <h1>502 Bad Gateway</h1> [31m</html>\n"


def test_references_no_vendor():
    tree = ast.parse(Path(iris.structured_hello.__file__).read_text(encoding="utf-8"))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in structured_hello.py"
            base = node.module or ""
            modules.append(base)
            modules += [f"{base}.{alias.name}" for alias in node.names]
    for module in modules:
        assert module != "openai"
        assert not module.startswith("openai.")
        assert not module.startswith("iris.providers")


def test_the_identity_is_that_of_the_mode_and_no_skill_is_named(fake_provider, monkeypatch):
    monkeypatch.setenv("IRIS_MODE", "professional")
    fake_provider.responses = [reply(GOOD)]
    assert main(["Ciao"]) == 0
    system = fake_provider.calls[0][0]["content"]
    soul = (PROJECT_ROOT / "SOUL.professional.md").read_text(encoding="utf-8").strip()
    assert system.startswith(soul)
    assert "## Skills" not in system and "meeting-notes" not in system
    assert fake_provider.tools_seen == [None]


def test_a_mode_that_is_not_there(fake_provider, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "ufficio")
    assert main(["Ciao"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("iris: ") and "ufficio" in line
    assert fake_provider.calls == []
