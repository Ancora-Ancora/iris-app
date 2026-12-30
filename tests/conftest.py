import os
from pathlib import Path

import pytest

from iris.config import PROJECT_ROOT
from iris.harness import gateway
from iris.runtime import reports
from tests.fakes import FakeProvider
from tests.project_env import ignore

NO_ENV = Path(__file__).resolve().parent / "no_env"

ENVIRONMENT_VARIABLES = (
    "OPENAI_API_KEY",
    "IRIS_MODEL",
    "IRIS_IDENTITY",
    "IRIS_MODE",
    "IRIS_PROVIDER",
    "IRIS_MAX_TURNS",
    "IRIS_MAX_SECONDS",
    "IRIS_MAX_TOKENS",
    "IRIS_CONTEXT_MAX_TOKENS",
    "IRIS_MAX_TOOL_RESULT_TOKENS",
    "IRIS_COMPACT_THRESHOLD",
    "IRIS_KEEP_RECENT",
    "IRIS_USER",
    "IRIS_BUDGET_MAX_TOKENS",
    "IRIS_BUDGET_MAX_COST",
    "IRIS_PRICES",
    "IRIS_EMBEDDING_MODEL",
    "IRIS_RETRIEVAL_MIN_SCORE",
    "IRIS_WEB_SEARCH",
    "IRIS_RULED_TABLES",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_PROFILE",
)


def _should_clean(node) -> bool:
    """Live tests need the developer's real environment; every other test gets a clean one."""
    return node.get_closest_marker("live") is None


@pytest.fixture(autouse=True)
def clean_environment(request, monkeypatch, tmp_path_factory):
    # Live tests included: no test may write in the memory of the person who runs it.
    monkeypatch.setenv("IRIS_DB", str(tmp_path_factory.mktemp("memory") / "iris.sqlite3"))
    monkeypatch.setenv("IRIS_DOCS", str(tmp_path_factory.mktemp("docs")))
    monkeypatch.setenv("IRIS_INDEX", str(tmp_path_factory.mktemp("index") / "knowledge"))
    monkeypatch.setenv("IRIS_FILES", str(tmp_path_factory.mktemp("files") / "files"))
    monkeypatch.setenv("IRIS_READINGS", str(tmp_path_factory.mktemp("readings") / "readings"))
    monkeypatch.setattr(reports, "REPORTS", tmp_path_factory.mktemp("reports"))
    if not _should_clean(request.node):
        return
    for name in ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    # Nor the .env of the project, here or in a program the test starts.
    ignore(monkeypatch.setattr)
    paths = (str(NO_ENV), str(PROJECT_ROOT), os.environ.get("PYTHONPATH"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))


@pytest.fixture
def registry_snapshot():
    """Restore the gateway registry after a test that registers providers."""
    saved = dict(gateway._REGISTRY)
    yield
    gateway._REGISTRY.clear()
    gateway._REGISTRY.update(saved)


@pytest.fixture
def fake_provider(monkeypatch, registry_snapshot):
    fake = FakeProvider()

    def factory(settings):
        fake.settings = settings
        return fake

    gateway.register_provider("fake", factory)
    monkeypatch.setenv("IRIS_PROVIDER", "fake")
    return fake
