from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from iris.config import ConfigError, Settings
from iris.harness.gateway import ProviderError, create_provider
from iris.providers.openai_provider import OpenAIProvider
from iris.schemas.llm import LLMResponse, ToolCall, Usage


def make_settings(api_key="k", model="gpt-6-luna", provider="openai"):
    return Settings(
        api_key=api_key,
        model=model,
        identity_path=Path("SOUL.md"),
        identity_label="SOUL.md",
        provider=provider,
    )


def make_response(**overrides):
    fields = dict(
        output_text="Ciao",
        usage=SimpleNamespace(input_tokens=12, output_tokens=5),
        status="completed",
        incomplete_details=None,
        output=[],
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class FakeClient:
    def __init__(self, response=None, error=None):
        self.calls = []
        self._response = response
        self._error = error
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]


def complete(response=None, messages=MESSAGES, settings=None):
    client = FakeClient(response or make_response())
    provider = OpenAIProvider(settings or make_settings(), client=client)
    return provider.complete(messages), client


def test_system_messages_become_instructions():
    _, client = complete()
    (request,) = client.calls
    assert request["instructions"] == "S"
    assert request["input"] == [{"role": "user", "content": "Q"}]
    assert request["store"] is False


def test_no_system_message_omits_instructions():
    _, client = complete(messages=[{"role": "user", "content": "Q"}])
    assert "instructions" not in client.calls[0]


def test_configured_model_is_used():
    _, client = complete(settings=make_settings(model="gpt-6.1-sol"))
    assert client.calls[0]["model"] == "gpt-6.1-sol"


def test_completed_answer_normalized():
    result, _ = complete()
    assert result == LLMResponse(
        content="Ciao", tool_calls=[], usage=Usage(12, 5), finish_reason="stop"
    )


def test_truncated_maps_to_length():
    result, _ = complete(
        make_response(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        )
    )
    assert result.finish_reason == "length"


def test_filtered_maps_to_content_filter():
    result, _ = complete(
        make_response(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="content_filter"),
        )
    )
    assert result.finish_reason == "content_filter"


def test_unknown_status_maps_to_other():
    result, _ = complete(make_response(status="failed"))
    assert result.finish_reason == "other"


def test_function_call_items_become_tool_calls():
    item = SimpleNamespace(
        type="function_call", call_id="c1", name="now", arguments='{"tz": "UTC"}'
    )
    result, _ = complete(make_response(output=[item]))
    assert result.tool_calls == [ToolCall(id="c1", name="now", arguments='{"tz": "UTC"}')]
    assert result.finish_reason == "tool_calls"


def test_missing_text_and_usage_normalize_to_empty():
    response = SimpleNamespace(status="completed", usage=None, output=[])
    result, _ = complete(response)
    assert result.content == ""
    assert result.usage == Usage(0, 0)


def test_vendor_error_is_not_retried():
    client = FakeClient(error=openai.OpenAIError("boom"))
    provider = OpenAIProvider(make_settings(), client=client)
    with pytest.raises(ProviderError, match="boom"):
        provider.complete(MESSAGES)
    assert len(client.calls) == 1


def test_missing_key_fails_before_client():
    with pytest.raises(ConfigError):
        OpenAIProvider(make_settings(api_key=None))


def test_default_client_has_no_retries(monkeypatch):
    built = {}

    def recorder(**kwargs):
        built.update(kwargs)
        return FakeClient()

    monkeypatch.setattr(openai, "OpenAI", recorder)
    OpenAIProvider(make_settings())
    assert built == {"api_key": "k", "max_retries": 0}


def test_created_through_registry(monkeypatch):
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: FakeClient())
    assert isinstance(create_provider(make_settings()), OpenAIProvider)
