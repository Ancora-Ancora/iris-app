import os
from types import SimpleNamespace

from iris.harness import gateway
from tests.conftest import ENVIRONMENT_VARIABLES, _should_clean


def _node(*, live: bool):
    marker = object() if live else None
    return SimpleNamespace(get_closest_marker=lambda name: marker if name == "live" else None)


def test_live_tests_keep_the_real_environment():
    assert _should_clean(_node(live=True)) is False


def test_other_tests_get_a_clean_environment():
    assert _should_clean(_node(live=False)) is True


def test_environment_variables_are_absent_in_a_normal_test():
    assert set(ENVIRONMENT_VARIABLES) == {
        "OPENAI_API_KEY", "IRIS_MODEL", "IRIS_IDENTITY", "IRIS_PROVIDER",
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
        "IRIS_MAX_TURNS", "IRIS_MAX_SECONDS", "IRIS_MAX_TOKENS",
        "IRIS_CONTEXT_MAX_TOKENS", "IRIS_MAX_TOOL_RESULT_TOKENS",
        "IRIS_COMPACT_THRESHOLD", "IRIS_KEEP_RECENT", "IRIS_USER", "IRIS_BUDGET_MAX_TOKENS",
        "IRIS_BUDGET_MAX_COST", "IRIS_PRICES", "IRIS_EMBEDDING_MODEL", "IRIS_RETRIEVAL_MIN_SCORE",
        "IRIS_WEB_SEARCH", "IRIS_RULED_TABLES",
    }
    for name in ENVIRONMENT_VARIABLES:
        assert name not in os.environ


def test_fake_provider_fixture_registers_and_selects_fake(fake_provider):
    assert os.environ["IRIS_PROVIDER"] == "fake"
    assert "fake" in gateway._REGISTRY
