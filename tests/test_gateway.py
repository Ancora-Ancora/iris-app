import subprocess
import sys
from pathlib import Path

import pytest

from iris.config import Settings
from iris.harness import gateway
from iris.harness.gateway import LLMProvider, create_provider, register_provider
from iris.schemas.llm import LLMResponse, Usage
from tests.fakes import FakeProvider


def make_settings(provider: str) -> Settings:
    return Settings(
        api_key=None,
        model="m",
        identity_path=Path("SOUL.md"),
        identity_label="SOUL.md",
        provider=provider,
    )


def test_default_provider_is_openai_path():
    assert gateway._REGISTRY["openai"] == "iris.providers.openai_provider:OpenAIProvider"


def test_registered_provider_is_created_with_settings(registry_snapshot):
    fake = FakeProvider()

    def factory(settings):
        fake.settings = settings
        return fake

    register_provider("fake", factory)
    settings = make_settings("fake")
    assert create_provider(settings) is fake
    assert fake.settings is settings


def test_unknown_provider_lists_known_ones(registry_snapshot):
    fake = FakeProvider()
    register_provider("fake", lambda settings: fake)
    with pytest.raises(ValueError) as excinfo:
        create_provider(make_settings("nope"))
    assert "nope" in str(excinfo.value)
    assert "openai" in str(excinfo.value)
    assert "anthropic" in str(excinfo.value)
    assert fake.calls == []


def test_llm_provider_is_abstract():
    with pytest.raises(TypeError):
        LLMProvider()


def test_importing_gateway_imports_no_vendor():
    code = (
        "import sys, iris.harness.gateway; "
        "assert 'openai' not in sys.modules; assert 'anthropic' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code])
    assert result.returncode == 0


def test_anthropic_entry_is_lazy():
    assert (
        gateway._REGISTRY["anthropic"]
        == "iris.providers.anthropic_provider:AnthropicProvider"
    )


def test_fake_provider_records_messages_and_tools():
    fake = FakeProvider()
    messages = [{"role": "user", "content": "hi"}]
    response = fake.complete(messages, tools=[{"name": "t"}])
    messages.append({"role": "user", "content": "later"})
    assert fake.calls == [[{"role": "user", "content": "hi"}]]
    assert fake.tools_seen == [[{"name": "t"}]]
    assert response == LLMResponse(content="Ciao", tool_calls=[], usage=Usage(12, 5), finish_reason="stop")


def test_fake_provider_raises_configured_error():
    fake = FakeProvider(error=RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        fake.complete([])
    assert fake.calls == [[]]
