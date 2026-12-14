from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from iris.config import ConfigError, Settings
from iris.harness.gateway import ProviderError, create_provider
from iris.providers import anthropic_provider
from iris.providers.anthropic_provider import AnthropicProvider
from iris.schemas.llm import LLMResponse, ToolCall, Usage


def make_settings(api_key="k", model="claude-opus-5-5"):
    return Settings(
        api_key=api_key,
        model=model,
        identity_path=Path("SOUL.md"),
        identity_label="SOUL.md",
        provider="anthropic",
    )


def make_response(content=None, stop_reason="end_turn", usage="default"):
    if content is None:
        content = [SimpleNamespace(type="text", text="Ciao")]
    if usage == "default":
        usage = SimpleNamespace(input_tokens=12, output_tokens=5)
    return SimpleNamespace(content=content, usage=usage, stop_reason=stop_reason)


THINKING = SimpleNamespace(type="thinking", thinking="")


class FakeClient:
    def __init__(self, response=None, error=None):
        self.calls = []
        self._response = response
        self._error = error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]


def complete(response=None, messages=MESSAGES, settings=None):
    client = FakeClient(response or make_response())
    provider = AnthropicProvider(settings or make_settings(), client=client)
    return provider.complete(messages), client


def test_system_messages_become_the_system_prompt():
    _, client = complete()
    (request,) = client.calls
    assert request["system"] == "S"
    assert request["messages"] == [{"role": "user", "content": "Q"}]
    assert request["max_tokens"] == 16000
    assert request["model"] == "claude-opus-5-5"
    for key in ("thinking", "fallbacks", "betas"):
        assert key not in request


def test_several_system_messages_are_joined():
    messages = [
        {"role": "system", "content": "A"},
        {"role": "system", "content": "B"},
        {"role": "user", "content": "Q"},
    ]
    _, client = complete(messages=messages)
    assert client.calls[0]["system"] == "A\n\nB"


def test_no_system_message_omits_system():
    _, client = complete(messages=[{"role": "user", "content": "Q"}])
    assert "system" not in client.calls[0]


def test_configured_claude_model_is_used():
    _, client = complete(settings=make_settings(model="claude-sonnet-5-5"))
    assert client.calls[0]["model"] == "claude-sonnet-5-5"


def test_text_parts_become_the_content():
    content = [
        THINKING,
        SimpleNamespace(type="text", text="Ci"),
        SimpleNamespace(type="text", text="ao"),
    ]
    result, _ = complete(make_response(content=content))
    assert result == LLMResponse("Ciao", [], Usage(12, 5), "stop")


def test_answer_without_text_has_empty_content():
    result, _ = complete(make_response(content=[THINKING]))
    assert result.content == ""


def test_missing_usage_is_zero():
    result, _ = complete(make_response(usage=None))
    assert result.usage == Usage(0, 0)


@pytest.mark.parametrize(
    "stop_reason, expected",
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("refusal", "content_filter"),
        ("pause_turn", "other"),
        (None, "other"),
        ("something_new", "other"),
    ],
)
def test_finish_reasons(stop_reason, expected):
    result, _ = complete(make_response(stop_reason=stop_reason))
    assert result.finish_reason == expected


def test_tool_use_blocks_become_tool_calls():
    content = [SimpleNamespace(type="tool_use", id="tu_1", name="lookup", input={"q": "x"})]
    result, _ = complete(make_response(content=content, stop_reason="tool_use"))
    assert result.tool_calls == [ToolCall("tu_1", "lookup", '{"q": "x"}')]
    assert result.finish_reason == "tool_calls"


def test_truncated_tool_call_maps_to_length():
    content = [SimpleNamespace(type="tool_use", id="tu_1", name="lookup", input={})]
    result, _ = complete(make_response(content=content, stop_reason="max_tokens"))
    assert result.tool_calls == [ToolCall("tu_1", "lookup", "{}")]
    assert result.finish_reason == "length"


def test_refusal_is_returned_not_rerouted():
    result, client = complete(make_response(stop_reason="refusal"))
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "claude-opus-5-5"
    assert result.finish_reason == "content_filter"


def test_claude_error_is_not_retried():
    error = anthropic.APIConnectionError(
        message="boom",
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"),
    )
    client = FakeClient(error=error)
    provider = AnthropicProvider(make_settings(), client=client)
    with pytest.raises(ProviderError) as excinfo:
        provider.complete(MESSAGES)
    assert "boom" in str(excinfo.value)
    assert len(client.calls) == 1


def test_missing_credentials_is_config_error():
    error = TypeError(
        "Could not resolve authentication method. Expected one of api_key, "
        "auth_token, or credentials to be set. Or for the `Authorization` header "
        "to be explicitly omitted"
    )
    provider = AnthropicProvider(make_settings(), client=FakeClient(error=error))
    with pytest.raises(ConfigError) as excinfo:
        provider.complete(MESSAGES)
    assert "ANTHROPIC_API_KEY" in str(excinfo.value)
    assert "ant auth login" in str(excinfo.value)


def test_other_type_error_propagates():
    provider = AnthropicProvider(
        make_settings(), client=FakeClient(error=TypeError("unexpected keyword"))
    )
    with pytest.raises(TypeError):
        provider.complete(MESSAGES)


@pytest.fixture
def recorder(monkeypatch):
    built = []
    monkeypatch.setattr(
        anthropic_provider.anthropic,
        "Anthropic",
        lambda **kwargs: built.append(kwargs) or FakeClient(make_response()),
    )
    return built


def test_default_client_gets_key_and_no_retries(recorder):
    AnthropicProvider(make_settings(api_key="k"))
    assert recorder == [{"api_key": "k", "max_retries": 0}]


def test_default_client_without_key_leaves_credentials_to_the_sdk(recorder):
    AnthropicProvider(make_settings(api_key=None))
    assert recorder == [{"api_key": None, "max_retries": 0}]


def test_created_through_registry(recorder):
    assert isinstance(create_provider(make_settings()), AnthropicProvider)
