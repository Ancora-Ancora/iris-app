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


def complete(response=None, messages=MESSAGES, settings=None, tools=None):
    client = FakeClient(response or make_response())
    provider = OpenAIProvider(settings or make_settings(), client=client)
    return provider.complete(messages, tools), client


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


TOOLS = [
    {"name": "save_note", "description": "Save a note", "parameters": {"type": "object"}},
    {"name": "recall", "description": "Recall", "parameters": {"type": "object"}},
]
CALLS = [ToolCall("c1", "save_note", '{"content": "x"}'), ToolCall("c2", "recall", "{}")]
CONVERSATION = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": "One moment", "tool_calls": CALLS},
    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    {"role": "tool", "tool_call_id": "c2", "content": "[]"},
]


def test_tools_offered():
    _, client = complete(tools=TOOLS)
    assert client.calls[0]["tools"] == [{"type": "function", "strict": False, **t} for t in TOOLS]


def test_only_name_description_and_parameters_are_sent():
    offered = [{**TOOLS[0], "risk": "critical"}]
    _, client = complete(tools=offered)
    assert client.calls[0]["tools"] == [{"type": "function", "strict": False, **TOOLS[0]}]


@pytest.mark.parametrize("tools", [None, []])
def test_no_tools_offered(tools):
    _, client = complete(tools=tools)
    assert "tools" not in client.calls[0]


def test_calls_and_outcomes_in_the_input():
    _, client = complete(messages=CONVERSATION)
    assert client.calls[0]["input"] == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "One moment"},
        {"type": "function_call", "call_id": "c1", "name": "save_note",
         "arguments": '{"content": "x"}'},
        {"type": "function_call", "call_id": "c2", "name": "recall", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        {"type": "function_call_output", "call_id": "c2", "output": "[]"},
    ]


@pytest.mark.parametrize("text", ["", "  "])
def test_blank_assistant_text_with_calls_gives_no_text_item(text):
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": text, "tool_calls": CALLS[:1]},
    ]
    _, client = complete(messages=messages)
    assert [i.get("type") for i in client.calls[0]["input"]] == [None, "function_call"]


def _two_calls(**overrides):
    items = [
        SimpleNamespace(type="function_call", call_id="c1", name="save_note",
                        arguments='{"content": "x"}'),
        SimpleNamespace(type="function_call", call_id="c2", name="recall", arguments="{}"),
    ]
    return make_response(output=items, **overrides)


def test_two_function_calls_in_order():
    result, _ = complete(_two_calls())
    assert result.tool_calls == CALLS
    assert result.finish_reason == "tool_calls"


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(status="incomplete",
              incomplete_details=SimpleNamespace(reason="max_output_tokens")), "length"),
        (dict(status="incomplete",
              incomplete_details=SimpleNamespace(reason="content_filter")), "content_filter"),
        (dict(status="failed"), "other"),
    ],
)
def test_calls_kept_when_answer_not_completed(overrides, reason):
    result, _ = complete(_two_calls(**overrides))
    assert [c.id for c in result.tool_calls] == ["c1", "c2"]
    assert result.finish_reason == reason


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


def test_text_and_image_go_in_one_message_in_order():
    parts = [{"type": "text", "text": "Che cosa vedi?"}, {"type": "image", "mime_type": "image/png", "data": b"abc"}]
    _, client = complete(messages=[{"role": "user", "content": parts}])
    assert client.calls[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Che cosa vedi?"},
                {"type": "input_image", "image_url": "data:image/png;base64,YWJj"},
            ],
        }
    ]
