import json
import logging

import pytest

from iris.harness.gateway import ProviderError
from iris.harness.output_parser import OutputValidationError, parse, parse_with_retry
from iris.schemas.domain import AgentResponse
from iris.schemas.llm import LLMResponse, Usage
from tests.examples import VALID
from tests.fakes import FakeProvider

MESSAGES = [
    {"role": "system", "content": "You are IRIS."},
    {"role": "user", "content": "Remind me to call Marta"},
]
GOOD = json.dumps(VALID[AgentResponse])
BAD = '{"message": "a"}'


def reply(text, finish_reason="stop", usage=Usage(12, 5)):
    return LLMResponse(content=text, tool_calls=[], usage=usage, finish_reason=finish_reason)


def test_corrected_at_the_second_attempt():
    provider = FakeProvider(responses=[reply(BAD), reply(GOOD)])
    messages = [dict(m) for m in MESSAGES]
    result = parse_with_retry(provider, messages, AgentResponse)
    assert isinstance(result, AgentResponse)
    assert len(provider.calls) == 2
    second = provider.calls[1]
    assert len(second) == 4
    assert second[:2] == MESSAGES
    assert second[2] == {"role": "assistant", "content": BAD}
    assert second[3]["role"] == "user"
    assert parse(BAD, AgentResponse)[1] in second[3]["content"]
    assert messages == MESSAGES and len(messages) == 2


def test_conforming_at_first():
    provider = FakeProvider(responses=[reply(GOOD)])
    parse_with_retry(provider, MESSAGES, AgentResponse)
    assert provider.calls == [MESSAGES]


def test_earlier_errors_stay_in_context():
    provider = FakeProvider(responses=[reply(BAD), reply("Ciao"), reply(GOOD)])
    parse_with_retry(provider, MESSAGES, AgentResponse, max_attempts=3)
    third = provider.calls[2]
    assert len(third) == 6
    assert third[2]["content"] == BAD
    assert parse(BAD, AgentResponse)[1] in third[3]["content"]
    assert third[4]["content"] == "Ciao"
    assert parse("Ciao", AgentResponse)[1] in third[5]["content"]


def test_truncated_answer():
    provider = FakeProvider(responses=[reply(BAD, "length"), reply(GOOD)])
    parse_with_retry(provider, MESSAGES, AgentResponse)
    correction = provider.calls[1][3]["content"]
    assert "truncated" in correction and "shorter" in correction

    provider = FakeProvider(responses=[reply(BAD, "stop"), reply(GOOD)])
    parse_with_retry(provider, MESSAGES, AgentResponse)
    assert "truncated" not in provider.calls[1][3]["content"]


def test_filtered_answer_is_not_called_truncated():
    provider = FakeProvider(responses=[reply(BAD, "content_filter"), reply(GOOD)])
    parse_with_retry(provider, MESSAGES, AgentResponse)
    assert "truncated" not in provider.calls[1][3]["content"]


def test_truncated_but_valid_is_accepted():
    provider = FakeProvider(responses=[reply(GOOD, "length")])
    assert isinstance(parse_with_retry(provider, MESSAGES, AgentResponse), AgentResponse)
    assert len(provider.calls) == 1


def test_empty_answer():
    provider = FakeProvider(responses=[reply(""), reply("")])
    with pytest.raises(OutputValidationError) as info:
        parse_with_retry(provider, MESSAGES, AgentResponse)
    assert all(m["content"].strip() for m in provider.calls[1])
    assert info.value.attempts[0].raw == ""


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_limit(limit):
    provider = FakeProvider(responses=[reply(BAD)])
    with pytest.raises(OutputValidationError):
        parse_with_retry(provider, MESSAGES, AgentResponse, max_attempts=limit)
    assert len(provider.calls) == limit


def test_default_limit():
    provider = FakeProvider(responses=[reply(BAD)])
    with pytest.raises(OutputValidationError):
        parse_with_retry(provider, MESSAGES, AgentResponse)
    assert len(provider.calls) == 2


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit(limit):
    provider = FakeProvider(responses=[reply(GOOD)])
    with pytest.raises(ValueError):
        parse_with_retry(provider, MESSAGES, AgentResponse, max_attempts=limit)
    assert provider.calls == []


@pytest.mark.parametrize(
    ("reason", "ending"),
    [("length", ", finish=length"), ("content_filter", ", finish=content_filter"), ("stop", "")],
)
def test_error_names_the_last_finish_reason(reason, ending):
    provider = FakeProvider(responses=[reply(BAD, "length"), reply(BAD, reason)])
    with pytest.raises(OutputValidationError) as info:
        parse_with_retry(provider, MESSAGES, AgentResponse)
    assert str(info.value) == (
        f"no valid AgentResponse after 2 attempts (tokens in=24 out=10{ending}): "
        f"{info.value.last_error}"
    )


def test_history():
    provider = FakeProvider(
        responses=[reply(BAD, "stop", Usage(12, 5)), reply("Ciao", "length", Usage(20, 7))]
    )
    with pytest.raises(OutputValidationError) as info:
        parse_with_retry(provider, MESSAGES, AgentResponse)
    error = info.value
    assert [a.raw for a in error.attempts] == [BAD, "Ciao"]
    assert [a.error for a in error.attempts] == [
        parse(BAD, AgentResponse)[1],
        parse("Ciao", AgentResponse)[1],
    ]
    assert [a.usage for a in error.attempts] == [Usage(12, 5), Usage(20, 7)]
    assert [a.finish_reason for a in error.attempts] == ["stop", "length"]
    assert error.usage == Usage(32, 12)
    assert error.last_error == error.attempts[-1].error
    assert str(error) == (
        f"no valid AgentResponse after 2 attempts (tokens in=32 out=12, finish=length): "
        f"{error.last_error}"
    )

    provider = FakeProvider(responses=[reply(BAD)])
    with pytest.raises(OutputValidationError) as info:
        parse_with_retry(provider, MESSAGES, AgentResponse, max_attempts=1)
    assert "after 1 attempt " in str(info.value)


def test_provider_failure_passes_through():
    failure = ProviderError("down")
    provider = FakeProvider(error=failure)
    with pytest.raises(ProviderError) as info:
        parse_with_retry(provider, MESSAGES, AgentResponse)
    assert info.value is failure
    assert len(provider.calls) == 1


def test_log(caplog):
    bad = '{"message": "a", "Marta Rossi": 1}'
    provider = FakeProvider(responses=[reply(bad), reply(GOOD)])
    with caplog.at_level(logging.INFO):
        parse_with_retry(provider, MESSAGES, AgentResponse)
    records = [r for r in caplog.records if r.name == "iris.harness.output_parser"]
    assert [r.getMessage() for r in records] == [
        "attempt 1/2: invalid, tokens in=12 out=5, finish=stop",
        "attempt 2/2: valid, tokens in=12 out=5, finish=stop",
    ]


def test_the_second_attempt_holds_the_image_and_the_error():
    image = {"type": "image", "mime_type": "image/png", "data": b"abc"}
    messages = [{"role": "user", "content": [{"type": "text", "text": "Le attività"}, image]}]
    provider = FakeProvider(responses=[reply(BAD), reply(GOOD)])
    assert isinstance(parse_with_retry(provider, messages, AgentResponse), AgentResponse)
    first, _, correction = provider.calls[1]
    assert first["content"][1] == image
    assert "not valid" in correction["content"]
