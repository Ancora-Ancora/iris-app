import os
from pathlib import Path

import pytest

from iris import config
from iris.config import ConfigError, PROJECT_ROOT, context_policy, load_settings, require_api_key
from iris.schemas.media import ExtractMode


def load(tmp_path, environ, env_text=None, cli=None):
    env_file = tmp_path / ".env"
    if env_text is not None:
        env_file.write_text(env_text, encoding="utf-8")
    return load_settings(cli_overrides=cli, environ=environ, env_file=env_file)


def test_defaults_apply_when_unset(tmp_path):
    s = load(tmp_path, {"OPENAI_API_KEY": "k"})
    assert s.model == "gpt-6-luna"
    assert s.provider == "openai"
    assert s.identity_label == "SOUL.md"
    assert s.identity_path == PROJECT_ROOT / "SOUL.md"
    assert s.api_key == "k"


def test_env_file_provides_key_and_model(tmp_path):
    s = load(tmp_path, {}, "OPENAI_API_KEY=from-file\nIRIS_MODEL=gpt-6-astra\n")
    assert s.api_key == "from-file"
    assert s.model == "gpt-6-astra"


def test_environment_wins_over_env_file(tmp_path):
    s = load(tmp_path, {"IRIS_MODEL": "env"}, "IRIS_MODEL=file\n")
    assert s.model == "env"


def test_command_line_wins_over_environment(tmp_path):
    s = load(tmp_path, {"IRIS_MODEL": "a"}, cli={"model": "b"})
    assert s.model == "b"


def test_none_cli_value_means_not_given(tmp_path):
    s = load(tmp_path, {"IRIS_MODEL": "a"}, cli={"model": None, "identity": None})
    assert s.model == "a"


def test_env_file_comments_blanks_and_quotes(tmp_path):
    s = load(tmp_path, {}, "# comment\n\nIRIS_MODEL=\"gpt-6-astra\"\nIRIS_PROVIDER='x'\n")
    assert s.model == "gpt-6-astra"
    assert s.provider == "x"


def test_value_keeps_text_after_first_equals(tmp_path):
    s = load(tmp_path, {}, "OPENAI_API_KEY=abc=def\n")
    assert s.api_key == "abc=def"


def test_whitespace_stripped_and_empty_means_unset(tmp_path):
    s = load(tmp_path, {"IRIS_MODEL": ""}, "IRIS_MODEL = gpt-6-astra\n")
    assert s.model == "gpt-6-astra"
    s = load(tmp_path, {}, "IRIS_MODEL=\n")
    assert s.model == "gpt-6-luna"


def test_no_env_file_is_not_an_error(tmp_path):
    s = load_settings(environ={"OPENAI_API_KEY": "k"}, env_file=tmp_path / "missing")
    assert s.api_key == "k"


def test_env_file_does_not_touch_os_environ(tmp_path, monkeypatch):
    monkeypatch.delenv("IRIS_MODEL", raising=False)
    load(tmp_path, {}, "IRIS_MODEL=x\n")
    assert "IRIS_MODEL" not in os.environ


def test_default_identity_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = load_settings(environ={}, env_file=tmp_path / ".env")
    assert s.identity_path == PROJECT_ROOT / "SOUL.md"
    assert (s.identity_path.parent / "pyproject.toml").exists()


def test_explicit_relative_identity(tmp_path):
    s = load(tmp_path, {}, cli={"identity": "ids/me.md"})
    assert s.identity_path == Path("ids/me.md")
    assert s.identity_label == "ids/me.md"
    s = load(tmp_path, {"IRIS_IDENTITY": "ids/me.md"})
    assert s.identity_path == Path("ids/me.md")
    assert s.identity_label == "ids/me.md"


def test_require_api_key_names_both_places(tmp_path):
    s = load(tmp_path, {})
    assert s.api_key is None
    with pytest.raises(ConfigError) as e:
        require_api_key(s)
    msg = str(e.value)
    assert "OPENAI_API_KEY" in msg and "environment" in msg and ".env" in msg


def test_require_api_key_returns_key(tmp_path):
    assert require_api_key(load(tmp_path, {"OPENAI_API_KEY": "k"})) == "k"


def test_env_file_that_is_a_directory_is_config_error(tmp_path):
    (tmp_path / ".env").mkdir()
    with pytest.raises(ConfigError) as exc:
        load_settings(environ={}, env_file=tmp_path / ".env")
    assert ".env" in str(exc.value)


def test_non_utf8_env_file_names_it(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_bytes(b"IRIS_MODEL=caff\xe8\xff\n")
    with pytest.raises(ConfigError) as exc:
        load_settings(environ={}, env_file=env_file)
    assert str(env_file) in str(exc.value)
    assert "UTF-8" in str(exc.value)


def test_bom_does_not_hide_first_env_key(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_bytes(b"\xef\xbb\xbfOPENAI_API_KEY=x\n")
    assert load_settings(environ={}, env_file=env_file).api_key == "x"


def test_export_and_inline_comments_are_not_supported(tmp_path):
    s = load(tmp_path, {}, "export OPENAI_API_KEY=x\nIRIS_MODEL=x # note\n")
    assert s.api_key is None
    assert s.model == "x # note"


def test_claude_default_model(tmp_path):
    s = load(tmp_path, {"IRIS_PROVIDER": "anthropic"})
    assert s.model == "claude-opus-5-5"
    assert s.provider == "anthropic"


def test_configured_model_wins_over_provider_default(tmp_path):
    environ = {"IRIS_PROVIDER": "anthropic", "IRIS_MODEL": "claude-sonnet-5-5"}
    assert load(tmp_path, environ).model == "claude-sonnet-5-5"
    assert load(tmp_path, environ, cli={"model": "m"}).model == "m"


def test_anthropic_key_from_env_file(tmp_path):
    text = "IRIS_PROVIDER=anthropic\nANTHROPIC_API_KEY=a-key\nOPENAI_API_KEY=o-key\n"
    assert load(tmp_path, {}, text).api_key == "a-key"


def test_anthropic_without_key_has_no_key(tmp_path):
    s = load(tmp_path, {"IRIS_PROVIDER": "anthropic", "OPENAI_API_KEY": "o-key"})
    assert s.api_key is None


def test_empty_anthropic_key_counts_as_unset(tmp_path):
    s = load(tmp_path, {"IRIS_PROVIDER": "anthropic"}, "ANTHROPIC_API_KEY=\n")
    assert s.api_key is None


def test_other_provider_keeps_openai_defaults(tmp_path):
    s = load(tmp_path, {"IRIS_PROVIDER": "fake", "OPENAI_API_KEY": "k"})
    assert s.api_key == "k"
    assert s.model == "gpt-6-luna"


def test_env_file_error_without_errno_keeps_its_message(tmp_path, monkeypatch):
    def fail(self, *args, **kwargs):
        raise OSError("device detached")

    monkeypatch.setattr(Path, "read_text", fail)
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {})
    assert str(excinfo.value).endswith("device detached")


def test_run_limits_defaults(tmp_path):
    s = load(tmp_path, {})
    assert (s.max_turns, s.max_seconds, s.max_tokens) == (8, None, None)


def test_run_limits_environment_wins_over_env_file(tmp_path):
    s = load(
        tmp_path,
        {"IRIS_MAX_TURNS": "3", "IRIS_MAX_SECONDS": "30"},
        env_text="IRIS_MAX_TURNS=5\nIRIS_MAX_TOKENS=900\n",
    )
    assert (s.max_turns, s.max_seconds, s.max_tokens) == (3, 30, 900)


def test_run_limits_command_line_wins_over_environment(tmp_path):
    s = load(
        tmp_path,
        {"IRIS_MAX_TURNS": "3", "IRIS_MAX_TOKENS": "100"},
        cli={"max_turns": "4", "max_seconds": "9", "max_tokens": None},
    )
    assert (s.max_turns, s.max_seconds, s.max_tokens) == (4, 9, 100)


@pytest.mark.parametrize("name", ["IRIS_MAX_TURNS", "IRIS_MAX_SECONDS", "IRIS_MAX_TOKENS"])
@pytest.mark.parametrize("bad", ["0", "-5", "molti", "1.5", "²"])
def test_run_limit_invalid_names_the_variable(tmp_path, name, bad):
    with pytest.raises(ConfigError, match=f"{name} must be a whole number greater than 0"):
        load(tmp_path, {name: bad})


def test_run_limit_invalid_on_command_line_names_the_variable(tmp_path):
    with pytest.raises(ConfigError, match="IRIS_MAX_SECONDS must be a whole number"):
        load(tmp_path, {}, cli={"max_seconds": "0"})


def test_context_limits_defaults(tmp_path):
    s = load(tmp_path, {})
    assert (s.context_max_tokens, s.max_tool_result_tokens) == (100_000, 2_000)


def test_context_limits_environment_and_env_file(tmp_path):
    s = load(
        tmp_path,
        {"IRIS_CONTEXT_MAX_TOKENS": "8000"},
        env_text="IRIS_MAX_TOOL_RESULT_TOKENS=1000\n",
    )
    assert (s.context_max_tokens, s.max_tool_result_tokens) == (8000, 1000)


def test_context_limits_environment_wins_over_env_file(tmp_path):
    s = load(
        tmp_path,
        {"IRIS_CONTEXT_MAX_TOKENS": "8000", "IRIS_MAX_TOOL_RESULT_TOKENS": "700"},
        env_text="IRIS_CONTEXT_MAX_TOKENS=9000\nIRIS_MAX_TOOL_RESULT_TOKENS=900\n",
    )
    assert (s.context_max_tokens, s.max_tool_result_tokens) == (8000, 700)


@pytest.mark.parametrize("bad", ["0", "molti"])
def test_context_budget_invalid_names_the_variable(tmp_path, bad):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {"IRIS_CONTEXT_MAX_TOKENS": bad})
    assert str(excinfo.value) == "IRIS_CONTEXT_MAX_TOKENS must be a whole number greater than 0"


def test_result_threshold_below_minimum(tmp_path):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {"IRIS_MAX_TOOL_RESULT_TOKENS": "499"})
    assert str(excinfo.value) == "IRIS_MAX_TOOL_RESULT_TOKENS must be at least 500"


@pytest.mark.parametrize("bad", ["0", "-5", "molti"])
def test_result_threshold_not_a_whole_number(tmp_path, bad):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {"IRIS_MAX_TOOL_RESULT_TOKENS": bad})
    assert (
        str(excinfo.value)
        == "IRIS_MAX_TOOL_RESULT_TOKENS must be a whole number greater than 0"
    )


def test_result_threshold_minimum_accepted(tmp_path):
    assert load(tmp_path, {"IRIS_MAX_TOOL_RESULT_TOKENS": "500"}).max_tool_result_tokens == 500


def test_compaction_defaults(tmp_path):
    s = load(tmp_path, {})
    assert (s.compact_threshold, s.keep_recent) == (0.8, 6)


def test_compaction_environment_and_env_file(tmp_path):
    s = load(
        tmp_path,
        {"IRIS_COMPACT_THRESHOLD": "1"},
        env_text="IRIS_KEEP_RECENT=0\n",
    )
    assert (s.compact_threshold, s.keep_recent) == (1.0, 0)


def test_compaction_empty_value_counts_as_unset(tmp_path):
    s = load(tmp_path, {"IRIS_COMPACT_THRESHOLD": "", "IRIS_KEEP_RECENT": ""})
    assert (s.compact_threshold, s.keep_recent) == (0.8, 6)


@pytest.mark.parametrize("good,expected", [("0", 0.0), ("0.5", 0.5), ("1.0", 1.0)])
def test_compact_threshold_accepted(tmp_path, good, expected):
    assert load(tmp_path, {"IRIS_COMPACT_THRESHOLD": good}).compact_threshold == expected


@pytest.mark.parametrize("bad", ["1.5", "-0.1", "0,8", "nan", "1e-1", ".8", "\u0660"])
def test_compact_threshold_invalid_names_the_variable(tmp_path, bad):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {"IRIS_COMPACT_THRESHOLD": bad})
    assert str(excinfo.value) == "IRIS_COMPACT_THRESHOLD must be a number from 0 to 1"


@pytest.mark.parametrize("bad", ["-1", "due", "1.5"])
def test_keep_recent_invalid_names_the_variable(tmp_path, bad):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {"IRIS_KEEP_RECENT": bad})
    assert str(excinfo.value) == "IRIS_KEEP_RECENT must be a whole number, 0 or more"


def test_context_budget_command_line_wins_over_environment(tmp_path):
    s = load(tmp_path, {"IRIS_CONTEXT_MAX_TOKENS": "8000"}, cli={"context_max_tokens": "5000"})
    assert s.context_max_tokens == 5000


def test_context_budget_command_line_zero_names_the_variable(tmp_path):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {}, cli={"context_max_tokens": "0"})
    assert str(excinfo.value) == "IRIS_CONTEXT_MAX_TOKENS must be a whole number greater than 0"


def test_context_policy_carries_the_four_values(tmp_path):
    s = load(
        tmp_path,
        {
            "IRIS_CONTEXT_MAX_TOKENS": "9000",
            "IRIS_COMPACT_THRESHOLD": "0.5",
            "IRIS_KEEP_RECENT": "2",
            "IRIS_MAX_TOOL_RESULT_TOKENS": "700",
        },
    )
    policy = context_policy(s)
    assert (
        policy.max_tokens,
        policy.compact_threshold,
        policy.keep_recent,
        policy.max_tool_result_tokens,
    ) == (9000, 0.5, 2, 700)


def test_ruled_tables_are_read_visually_by_default(tmp_path):
    assert load(tmp_path, {}).ruled_tables is ExtractMode.VISUAL
    assert load(tmp_path, {"IRIS_RULED_TABLES": ""}, "IRIS_RULED_TABLES=\n").ruled_tables is ExtractMode.VISUAL


def test_ruled_tables_from_the_environment_and_from_the_file(tmp_path):
    assert load(tmp_path, {"IRIS_RULED_TABLES": "text"}).ruled_tables is ExtractMode.TEXT
    assert load(tmp_path, {}, "IRIS_RULED_TABLES=text\n").ruled_tables is ExtractMode.TEXT


@pytest.mark.parametrize("value", ["auto", "Text"])
def test_ruled_tables_not_valid(tmp_path, value):
    with pytest.raises(ConfigError) as excinfo:
        load(tmp_path, {"IRIS_RULED_TABLES": value})
    assert str(excinfo.value) == "IRIS_RULED_TABLES must be visual or text"


def test_the_mode_is_none_when_nobody_chose(tmp_path):
    assert load(tmp_path, {}).mode is None
    assert load(tmp_path, {"IRIS_MODE": ""}, "IRIS_MODE=\n", cli={"mode": None}).mode is None


def test_the_mode_from_the_environment_and_from_the_file(tmp_path):
    assert load(tmp_path, {"IRIS_MODE": "professional"}).mode == "professional"
    assert load(tmp_path, {}, "IRIS_MODE=professional\n").mode == "professional"


def test_the_mode_on_the_command_line_wins(tmp_path):
    s = load(tmp_path, {"IRIS_MODE": "professional"}, cli={"mode": "personal"})
    assert s.mode == "personal"


def test_the_folders_of_modes_and_skills_are_the_project_s(tmp_path):
    s = load(tmp_path, {})
    assert (s.modes_path, s.skills_path) == (PROJECT_ROOT / "modes", PROJECT_ROOT / "iris" / "skills")


def test_the_folders_of_modes_and_skills_follow_the_module(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODES_FOLDER", tmp_path / "m")
    monkeypatch.setattr(config, "SKILLS_FOLDER", tmp_path / "s")
    s = load(tmp_path, {})
    assert (s.modes_path, s.skills_path) == (tmp_path / "m", tmp_path / "s")
