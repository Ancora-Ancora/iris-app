import json

import pytest

from iris.harness.output_parser import parse, schema_instructions
from iris.schemas.domain import AgentResponse, Note, Schema
from tests.examples import VALID

OK = VALID[AgentResponse]


def _dump(**changes) -> str:
    return json.dumps({**OK, **changes}, ensure_ascii=False)


@pytest.mark.parametrize("cls", list(VALID))
def test_conforming_output(cls):
    value, error = parse(json.dumps(VALID[cls]), cls)
    assert isinstance(value, cls)
    assert error is None


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "Ciao", '{"message": "a', "[1]", "null", "[" * 5000, '"\ud800"'],
)
def test_malformed_text_returns_an_error(raw):
    value, error = parse(raw, AgentResponse)
    assert value is None
    assert isinstance(error, str) and error
    assert "\n" not in error


def test_syntax_error_names_the_position():
    _, error = parse('{"message": ', AgentResponse)
    assert "line 1 column" in error


def test_all_problems_in_one_error():
    _, error = parse('{"message": "a", "needs_approval": "yes"}', AgentResponse)
    assert "actions" in error
    assert "needs_approval" in error


def test_unknown_field():
    _, error = parse(_dump(extra_field=1), AgentResponse)
    assert "extra_field" in error
    _, error = parse(_dump(**{"a\nb": 1}), AgentResponse)
    assert error and "\n" not in error


def test_control_characters_stay_out_of_errors():
    _, error = parse(_dump(**{"\x1b[31mx": 1}), AgentResponse)
    assert error and error.isprintable()
    assert "[31mx" in error and "Extra inputs" in error


def test_nested_position():
    _, error = parse(_dump(actions=["ok", " "]), AgentResponse)
    assert "actions.1" in error


def test_received_value_not_repeated():
    _, error = parse(_dump(needs_approval="segreto"), AgentResponse)
    assert error and "segreto" not in error


@pytest.mark.parametrize(
    "template",
    [
        "```\n{}\n```",
        "```json\n{}\n```",
        "```JSON\n{}\n```",
        "```json\r\n{}\r\n```",
        "\n\n```json\n{}\n```\n\n",
    ],
)
def test_code_block(template):
    value, error = parse(template.format(_dump()), AgentResponse)
    assert error is None
    assert value.message == OK["message"]


def test_backticks_inside_the_json():
    message = "use ``` to fence code"
    value, error = parse(f"```json\n{_dump(message=message)}\n```", AgentResponse)
    assert error is None
    assert value.message == message


@pytest.mark.parametrize(
    "raw",
    [
        "Here you go: " + _dump(),
        _dump() + " Hope it helps.",
        "Here you go:\n```json\n" + _dump() + "\n```",
        "```json\n" + _dump() + "\n```\nHope it helps.",
        "```json\n" + _dump() + "\n```\n```json\n" + _dump() + "\n```",
        "```python\n" + _dump() + "\n```",
    ],
)
def test_text_around_json(raw):
    value, error = parse(raw, AgentResponse)
    assert value is None
    assert error


def test_parse_never_raises():
    class Boom(Schema):
        @classmethod
        def model_validate_json(cls, *args, **kwargs):
            raise TypeError("boom")

    value, error = parse("{}", Boom)
    assert value is None
    assert "boom" in error


def test_schema_instructions():
    text = schema_instructions(AgentResponse)
    for word in ("message", "actions", "needs_approval", "proposed"):
        assert word in text
    assert json.dumps(AgentResponse.model_json_schema(), ensure_ascii=False) in text
    assert "exactly one JSON object and nothing else" in text
    for name, field in AgentResponse.model_fields.items():
        assert field.description, name
        assert field.description in text
    note = schema_instructions(Note)
    assert "created_at" in note
    assert "needs_approval" not in note


def test_duplicate_key_is_refused():
    raw = '{"message": "a", "actions": [], "needs_approval": true, "needs_approval": false}'
    value, error = parse(raw, AgentResponse)
    assert value is None
    assert "needs_approval" in error


def test_duplicate_key_in_a_code_block():
    raw = '```json\n{"message": "a", "needs_approval": true, "needs_approval": false}\n```'
    value, error = parse(raw, AgentResponse)
    assert value is None
    assert "needs_approval" in error


def test_duplicate_key_and_missing_field_both_named():
    value, error = parse('{"message": "a", "message": "b"}', AgentResponse)
    assert value is None
    assert "duplicate key: message" in error
    assert "needs_approval" in error


def test_many_problems_are_bounded():
    _, error = parse(_dump(actions=list(range(20000))), AgentResponse)
    assert "actions.0" in error and "actions.9" in error and "actions.10" not in error
    assert error.endswith("and 19990 more problems")
    assert len(error) < 2500


def test_long_unknown_field_is_bounded():
    _, error = parse(_dump(**{"x" * 100000: 1}), AgentResponse)
    assert len(error) <= 200 and error.endswith("…")


def test_duplicate_key_in_a_nested_object_is_refused():
    raw = '{"message": "a", "actions": [], "needs_approval": false, "extra": {"k": 1, "k": 2}}'
    value, error = parse(raw, AgentResponse)
    assert value is None
    assert "duplicate key: k" in error


def test_ten_problems_are_all_named():
    _, error = parse(_dump(actions=list(range(10))), AgentResponse)
    for index in range(10):
        assert f"actions.{index}: " in error
    assert "more problem" not in error
