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


def complete(response=None, messages=MESSAGES, settings=None, tools=None):
    client = FakeClient(response or make_response())
    provider = AnthropicProvider(settings or make_settings(), client=client)
    return provider.complete(messages, tools), client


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


def test_two_tool_use_blocks_stay_in_order():
    content = [
        SimpleNamespace(type="tool_use", id="tu_1", name="save_note", input={"content": "x"}),
        SimpleNamespace(type="tool_use", id="tu_2", name="recall", input={"query": "y"}),
    ]
    result, _ = complete(make_response(content=content, stop_reason="tool_use"))
    assert result.tool_calls == [
        ToolCall("tu_1", "save_note", '{"content": "x"}'),
        ToolCall("tu_2", "recall", '{"query": "y"}'),
    ]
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


def test_credentials_lost_at_the_call_are_a_provider_error():
    error = anthropic.CredentialsError("token file not readable")
    provider = AnthropicProvider(make_settings(), client=FakeClient(error=error))
    with pytest.raises(ProviderError, match="token file not readable"):
        provider.complete(MESSAGES)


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
    assert client.calls[0]["tools"] == [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in TOOLS
    ]
    assert "tool_choice" not in client.calls[0]


def test_only_name_description_and_parameters_reach_the_vendor():
    tool = {**TOOLS[0], "risk": "side_effect", "strict": True}
    _, client = complete(tools=[tool])
    assert set(client.calls[0]["tools"][0]) == {"name", "description", "input_schema"}


@pytest.mark.parametrize("tools", [None, []])
def test_no_tools_and_no_calls_sends_neither_tools_nor_choice(tools):
    _, client = complete(tools=tools)
    assert "tools" not in client.calls[0]
    assert "tool_choice" not in client.calls[0]


def test_calls_and_outcomes_in_the_messages():
    _, client = complete(messages=CONVERSATION)
    assert client.calls[0]["messages"] == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "One moment"},
            {"type": "tool_use", "id": "c1", "name": "save_note", "input": {"content": "x"}},
            {"type": "tool_use", "id": "c2", "name": "recall", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "ok"},
            {"type": "tool_result", "tool_use_id": "c2", "content": "[]"}]},
    ]


def test_second_request_declares_only_the_called_names():
    _, client = complete(messages=CONVERSATION)
    request = client.calls[0]
    assert [t["name"] for t in request["tools"]] == ["save_note", "recall"]
    assert all(t["input_schema"] == {"type": "object"} for t in request["tools"])
    assert request["tool_choice"] == {"type": "none"}


def test_a_name_called_twice_is_declared_once():
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [
            ToolCall("c1", "recall", "{}"), ToolCall("c2", "recall", "{}")]},
        {"role": "tool", "tool_call_id": "c1", "content": "a"},
        {"role": "tool", "tool_call_id": "c2", "content": "b"},
    ]
    _, client = complete(messages=messages)
    assert [t["name"] for t in client.calls[0]["tools"]] == ["recall"]


@pytest.mark.parametrize("text", ["", "  "])
def test_blank_assistant_text_with_calls_gives_no_text_block(text):
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": text, "tool_calls": CALLS[:1]},
    ]
    _, client = complete(messages=messages)
    blocks = client.calls[0]["messages"][1]["content"]
    assert [b["type"] for b in blocks] == ["tool_use"]


@pytest.mark.parametrize("arguments", ["{", "[1]", ""])
def test_arguments_that_are_not_an_object_become_empty_input(arguments):
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": [ToolCall("c1", "recall", arguments)]},
    ]
    _, client = complete(messages=messages)
    assert client.calls[0]["messages"][1]["content"][0]["input"] == {}


def test_offered_tools_win_over_the_rebuilt_ones():
    _, client = complete(messages=CONVERSATION, tools=TOOLS)
    request = client.calls[0]
    assert request["tools"] == [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in TOOLS
    ]
    assert "tool_choice" not in request


def test_truncated_tool_use_answer_keeps_the_call():
    content = [SimpleNamespace(type="tool_use", id="c9", name="recall", input={"a": 1})]
    result, _ = complete(make_response(content=content, stop_reason="max_tokens"))
    assert result.finish_reason == "length"
    assert result.tool_calls == [ToolCall("c9", "recall", '{"a": 1}')]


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


def test_very_deep_arguments_are_rebuilt_as_an_empty_input():
    from iris.providers.anthropic_provider import _tool_input

    assert _tool_input("[" * 100000 + "]" * 100000) == {}
    assert _tool_input('{"a": ' * 100000) == {}


def test_text_and_image_go_in_one_message_in_order():
    parts = [{"type": "text", "text": "Che cosa vedi?"}, {"type": "image", "mime_type": "image/png", "data": b"abc"}]
    _, client = complete(messages=[{"role": "user", "content": parts}])
    assert client.calls[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Che cosa vedi?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YWJj"}},
            ],
        }
    ]
