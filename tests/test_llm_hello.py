import ast
from pathlib import Path

import pytest

import iris.llm_hello
import iris.modes
from iris.config import PROJECT_ROOT
from iris.harness import gateway
from iris.harness.gateway import ProviderError
from iris.llm_hello import main
from iris.schemas.llm import LLMResponse, Usage
from tests.fakes import FakeProvider

FIXTURES = Path(__file__).parent / "fixtures"
SOUL = (PROJECT_ROOT / "SOUL.md").read_text(encoding="utf-8").strip()


@pytest.fixture(autouse=True)
def in_empty_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_answer_printed(fake_provider, capsys):
    assert main(["Chi sei?"]) == 0
    assert capsys.readouterr().out == "Ciao\n"
    assert fake_provider.calls == [
        [{"role": "system", "content": SOUL}, {"role": "user", "content": "Chi sei?"}]
    ]


def test_unquoted_question_is_joined(fake_provider):
    assert main(["Chi", "sei?"]) == 0
    assert fake_provider.calls[0][1] == {"role": "user", "content": "Chi sei?"}


def test_verbose_line(registry_snapshot, capsys):
    fake = FakeProvider()
    gateway.register_provider("openai", lambda settings: fake)
    assert main(["--verbose", "Chi sei?"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Ciao\n"
    assert captured.err == "[provider=openai model=gpt-6-luna mode=personal identity=SOUL.md tokens in=12 out=5 finish=stop]\n"


def test_verbose_help_names_the_provider(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "print provider, model, identity and token usage to stderr" in out


def test_model_override(fake_provider):
    assert main(["--model", "gpt-6.1-sol", "Chi sei?"]) == 0
    assert fake_provider.settings.model == "gpt-6.1-sol"


def test_verbose_labels_show_overrides(fake_provider, capsys):
    path = str(FIXTURES / "identity_b.md")
    assert main(["--verbose", "--model", "gpt-6.1-sol", "--identity", path, "Chi sei?"]) == 0
    err = capsys.readouterr().err
    assert "model=gpt-6.1-sol" in err
    assert f"identity={path}" in err


def test_identity_override(fake_provider):
    path = FIXTURES / "identity_b.md"
    assert main(["--identity", str(path), "Chi sei?"]) == 0
    assert fake_provider.calls[0][0]["content"] == path.read_text(encoding="utf-8").strip()


def test_truncated_answer_is_not_an_error(fake_provider, capsys):
    fake_provider.response = LLMResponse(
        content="Ciao tron", tool_calls=[], usage=Usage(12, 5), finish_reason="length"
    )
    assert main(["--verbose", "Chi sei?"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Ciao tron\n"
    assert "finish=length" in captured.err


def test_empty_answer_prints_empty_line(fake_provider, capsys):
    fake_provider.response = LLMResponse(content="", tool_calls=[], usage=Usage(0, 0), finish_reason="other")
    assert main(["Chi sei?"]) == 0
    assert capsys.readouterr().out == "\n"


def test_missing_question_is_usage_error(fake_provider, capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_provider_failure_is_one_line(fake_provider, capsys):
    fake_provider.error = ProviderError("boom")
    assert main(["Chi sei?"]) == 1
    captured = capsys.readouterr()
    assert captured.err == "iris: boom\n"
    assert "Traceback" not in captured.err


def test_multi_line_provider_error_is_one_line(fake_provider, capsys):
    fake_provider.error = ProviderError("<html>\r\n<h1>502 Bad Gateway</h1>\n\x1b[31m</html>")
    assert main(["Ciao"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "iris: <html> <h1>502 Bad Gateway</h1> [31m</html>\n"


def test_missing_identity_makes_no_call(fake_provider, capsys):
    assert main(["--identity", "missing.md", "Chi sei?"]) == 1
    assert "missing.md" in capsys.readouterr().err
    assert fake_provider.calls == []


def test_empty_identity_makes_no_call(fake_provider, tmp_path, capsys):
    empty = tmp_path / "empty.md"
    empty.write_text("  \n", encoding="utf-8")
    assert main(["--identity", str(empty), "Chi sei?"]) == 1
    assert "empty.md" in capsys.readouterr().err
    assert fake_provider.calls == []


def test_unreadable_identity_is_one_line(fake_provider, tmp_path, capsys):
    assert main(["--identity", str(tmp_path), "Chi sei?"]) == 1
    err = capsys.readouterr().err
    assert str(tmp_path) in err
    assert err.startswith("iris: ")
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    assert fake_provider.calls == []


def test_unreadable_env_file_is_one_line(fake_provider, tmp_path, capsys):
    (tmp_path / ".env").mkdir()
    assert main(["Chi sei?"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("iris: ")
    assert ".env" in err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    assert fake_provider.calls == []


def test_unknown_provider_is_one_line(fake_provider, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_PROVIDER", "nope")
    assert main(["Chi sei?"]) == 1
    err = capsys.readouterr().err
    assert "nope" in err
    assert "openai" in err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err
    assert fake_provider.calls == []


@pytest.mark.parametrize(
    "entry", ["iris.providers.no_such_module:Provider", "iris.providers.openai_provider:NoSuchClass"]
)
def test_unloadable_provider_is_one_line(entry, registry_snapshot, monkeypatch, capsys):
    gateway._REGISTRY["broken"] = entry
    monkeypatch.setenv("IRIS_PROVIDER", "broken")
    assert main(["Chi sei?"]) == 1
    err = capsys.readouterr().err
    assert "broken" in err
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err


def test_second_provider_needs_no_caller_change(fake_provider, capsys):
    assert main(["Chi sei?"]) == 0
    assert capsys.readouterr().out == "Ciao\n"


def test_entry_point_references_no_vendor():
    tree = ast.parse(Path(iris.llm_hello.__file__).read_text(encoding="utf-8"))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in llm_hello.py"
            base = node.module or ""
            modules.append(base)
            modules += [f"{base}.{alias.name}" for alias in node.names]
    for module in modules:
        assert module != "openai"
        assert not module.startswith("openai.")
        assert not module.startswith("iris.providers")


def test_identity_content_in_system_prompt(fake_provider):
    main(["Chi sei?"])
    assert fake_provider.calls[0][0]["content"] == SOUL


def test_edited_identity_picked_up(fake_provider, tmp_path):
    identity = tmp_path / "me.md"
    identity.write_text("first version\n", encoding="utf-8")
    main(["--identity", str(identity), "Chi sei?"])
    identity.write_text("second version\n", encoding="utf-8")
    main(["--identity", str(identity), "Chi sei?"])
    assert fake_provider.calls[0][0]["content"] == "first version"
    assert fake_provider.calls[1][0]["content"] == "second version"


def test_identity_path_is_passed_as_str(fake_provider, monkeypatch):
    received = []
    monkeypatch.setattr(iris.modes, "load_system_prompt", lambda path: received.append(path) or "S")
    assert main(["Chi sei?"]) == 0
    assert len(received) == 1 and type(received[0]) is str


def test_two_identities_two_prompts(fake_provider):
    main(["--identity", str(FIXTURES / "identity_a.md"), "Chi sei?"])
    main(["--identity", str(FIXTURES / "identity_b.md"), "Chi sei?"])
    assert "PERSONALE" in fake_provider.calls[0][0]["content"]
    assert "UFFICIO" in fake_provider.calls[1][0]["content"]


def test_starts_from_env_file(fake_provider, tmp_path, monkeypatch):
    monkeypatch.delenv("IRIS_PROVIDER")
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=from-file\nIRIS_MODEL=gpt-6-astra\nIRIS_PROVIDER=fake\n",
        encoding="utf-8",
    )
    assert main(["Chi sei?"]) == 0
    assert fake_provider.settings.api_key == "from-file"
    assert fake_provider.settings.model == "gpt-6-astra"


def test_no_key_anywhere(capsys, monkeypatch):
    import openai

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("IRIS_PROVIDER", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("no client may be built without a key")

    monkeypatch.setattr(openai, "OpenAI", forbidden)
    assert main(["Chi sei?"]) == 1
    err = capsys.readouterr().err
    assert "OPENAI_API_KEY" in err
    assert "environment" in err
    assert ".env" in err


@pytest.fixture
def claude_client(monkeypatch):
    from types import SimpleNamespace

    import iris.providers.anthropic_provider as anthropic_provider

    class FakeClaudeClient:
        def __init__(self):
            self.calls = []
            self.error = None
            self.response = SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Ciao")],
                usage=SimpleNamespace(input_tokens=12, output_tokens=5),
                stop_reason="end_turn",
            )
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **kwargs):
            self.calls.append(kwargs)
            if self.error:
                raise self.error
            return self.response

    client = FakeClaudeClient()
    monkeypatch.setenv("IRIS_PROVIDER", "anthropic")
    monkeypatch.setattr(anthropic_provider.anthropic, "Anthropic", lambda **kwargs: client)
    return client


def test_verbose_line_names_claude(claude_client, capsys):
    assert main(["--verbose", "Chi sei?"]) == 0
    assert capsys.readouterr().err.startswith("[provider=anthropic model=claude-opus-5-5 ")


def test_answer_printed_through_claude(claude_client, capsys):
    assert main(["Chi sei?"]) == 0
    assert capsys.readouterr().out == "Ciao\n"
    (request,) = claude_client.calls
    assert request["system"] == SOUL
    assert request["messages"] == [{"role": "user", "content": "Chi sei?"}]
    assert request["model"] == "claude-opus-5-5"


def test_no_claude_credentials_is_one_line(claude_client, capsys):
    claude_client.error = TypeError(
        'Could not resolve authentication method. Expected one of api_key, auth_token, '
        "or credentials to be set."
    )
    assert main(["Chi sei?"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("iris: ")
    assert len(captured.err.strip().splitlines()) == 1
    assert "ANTHROPIC_API_KEY" in captured.err
    assert "ant auth login" in captured.err
    assert "Traceback" not in captured.err


def test_the_identity_is_that_of_the_mode_and_no_skill_is_named(fake_provider, monkeypatch):
    monkeypatch.setenv("IRIS_MODE", "professional")
    assert main(["Chi sei?"]) == 0
    soul = (PROJECT_ROOT / "SOUL.professional.md").read_text(encoding="utf-8").strip()
    assert fake_provider.calls[0][0]["content"] == soul
    assert fake_provider.tools_seen == [None]


def test_a_relative_identity_is_read_from_the_current_directory(fake_provider, tmp_path, capsys):
    (tmp_path / "me.md").write_text("Sono io.\n", encoding="utf-8")
    assert main(["--identity", "me.md", "--verbose", "Chi sei?"]) == 0
    assert fake_provider.calls[0][0]["content"] == "Sono io."
    assert " mode=personal identity=me.md " in capsys.readouterr().err


def test_a_mode_that_is_not_there(fake_provider, monkeypatch, capsys):
    monkeypatch.setenv("IRIS_MODE", "ufficio")
    assert main(["Chi sei?"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("iris: ") and "ufficio" in line
    assert fake_provider.calls == []
