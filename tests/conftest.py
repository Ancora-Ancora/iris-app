import pytest

from iris.harness import gateway
from tests.fakes import FakeProvider

ENVIRONMENT_VARIABLES = ("OPENAI_API_KEY", "IRIS_MODEL", "IRIS_IDENTITY", "IRIS_PROVIDER")


def _should_clean(node) -> bool:
    """Live tests need the developer's real environment; every other test gets a clean one."""
    return node.get_closest_marker("live") is None


@pytest.fixture(autouse=True)
def clean_environment(request, monkeypatch):
    if not _should_clean(request.node):
        return
    for name in ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_provider(monkeypatch):
    saved = dict(gateway._REGISTRY)
    fake = FakeProvider()

    def factory(settings):
        fake.settings = settings
        return fake

    gateway.register_provider("fake", factory)
    monkeypatch.setenv("IRIS_PROVIDER", "fake")
    yield fake
    gateway._REGISTRY.clear()
    gateway._REGISTRY.update(saved)
