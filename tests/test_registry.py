import json

import pytest
from pydantic import BaseModel, ValidationError

from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel, ToolError, ToolResult, ToolSpec
from iris.tools.registry import ToolRegistry

ECHO_PARAMETERS = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "minLength": 1},
        "channel": {"type": "string", "enum": ["email", "telegram", "phone"]},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["text"],
    "additionalProperties": False,
}


def echo_spec(**changes):
    values = {
        "name": "echo",
        "description": "Repeats the text.",
        "parameters": ECHO_PARAMETERS,
        "risk": RiskLevel.READ_ONLY,
    }
    values.update(changes)
    return ToolSpec(**values)


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, **arguments):
        self.calls.append(arguments)
        return f"echo: {arguments['text']}"


@pytest.fixture
def recorder():
    return Recorder()


@pytest.fixture
def registry(recorder):
    registry = ToolRegistry()
    registry.register(echo_spec(), recorder)
    return registry


def call(arguments, name="echo", call_id="c1"):
    return ToolCall(call_id, name, arguments)


BAD_ARGUMENTS = [
    ("", ["not valid JSON"]),
    ("{", ["not valid JSON"]),
    ('{"text": NaN}', ["not valid JSON"]),
    ("[1]", ["must be a JSON object"]),
    ("null", ["must be a JSON object"]),
    ("{}", ["text: missing"]),
    ('{"text": "a", "zz": 1, "yy": 2}', ["zz: unknown field", "yy: unknown field"]),
    ('{"text": 5}', ["text: must be a string"]),
    ('{"text": "a", "channel": "fax"}', ["channel: must be one of", "email"]),
    ('{"text": "a", "text": "b"}', ["duplicate key: text"]),
    ('{"text": "a\\u202e"}', ["text: holds the invisible character U+202E"]),
    ('{"text": "a", "tags": ["\\u200b"]}', ["tags.0: holds the invisible character U+200B"]),
    ('{"text": "  "}', ["text: no visible character"]),
    ('{"text": ""}', ["text:"]),
]


@pytest.mark.parametrize(("arguments", "expected"), BAD_ARGUMENTS)
def test_invalid_arguments_do_not_run(registry, recorder, arguments, expected):
    result = registry.execute(call(arguments))
    assert result.call_id == "c1"
    assert result.content == ""
    assert result.error is not None
    for text in expected:
        assert text in result.error
    assert "\n" not in result.error
    assert recorder.calls == []
    assert registry.check(call(arguments)) == result


@pytest.mark.parametrize(
    ("arguments", "position"),
    [
        ("", "line 1 column 0"),
        ('{"text": }', "line 1 column 10"),
        ('{"text": "a",\n "tags": oops}', "line 2 column 10"),
        ('{"text": NaN}', "line 1 column 10"),
    ],
)
def test_bad_json_names_its_position(registry, arguments, position):
    error = registry.execute(call(arguments)).error
    assert "not valid JSON" in error and position in error
    assert "oops" not in error


def test_error_does_not_repeat_the_received_value(registry):
    result = registry.execute(call('{"text": "a", "channel": "fax"}'))
    assert "fax" not in result.error
    result = registry.execute(call('{"text": 987654}'))
    assert "987654" not in result.error


def test_deeply_nested_arguments_are_an_error(registry, recorder):
    result = registry.execute(call("[" * 100000))
    assert result.error and result.content == ""
    assert registry.check(call("[" * 100000)) == result
    assert recorder.calls == []


def test_problems_are_limited(registry):
    arguments = json.dumps({f"k{i}": 1 for i in range(30)})
    result = registry.execute(call(arguments))
    assert "and 21 more problems" in result.error


def test_unknown_tool(registry):
    result = registry.execute(call("{}", name="nope"))
    assert result.call_id == "c1" and result.content == ""
    assert "nope" in result.error and "echo" in result.error
    assert registry.check(call("{}", name="nope")) == result


def test_valid_call(registry, recorder):
    assert registry.check(call('{"text": "hi"}')) is None
    assert registry.execute(call('{"text": "hi"}')) == ToolResult("c1", "echo: hi", None)
    assert recorder.calls == [{"text": "hi"}]


def test_valid_optional_arguments(registry):
    arguments = '{"text": "hi", "channel": "email", "tags": ["a", "b"]}'
    assert registry.execute(call(arguments)).error is None


class Point(BaseModel):
    x: int


def point_error(**_):
    Point(x="secret-value")


@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        (RuntimeError("a\nb"), "a b"),
        (RuntimeError(), "RuntimeError"),
        (ToolError("several", "x", "y"), "several; x; y"),
    ],
)
def test_failing_function(exception, expected):
    def boom(**_):
        raise exception

    registry = ToolRegistry()
    registry.register(echo_spec(), boom)
    result = registry.execute(call('{"text": "hi"}'))
    assert result == ToolResult("c1", "", expected)


def test_pydantic_error_names_the_field_not_the_value():
    registry = ToolRegistry()
    registry.register(echo_spec(), point_error)
    with pytest.raises(ValidationError):
        point_error()
    result = registry.execute(call('{"text": "hi"}'))
    assert result.content == ""
    assert result.error.startswith("x:")
    assert "secret-value" not in result.error
    assert "\n" not in result.error


def test_non_string_result_is_an_error():
    registry = ToolRegistry()
    registry.register(echo_spec(), lambda **_: 42)
    result = registry.execute(call('{"text": "hi"}'))
    assert result.content == "" and result.error and "text" in result.error


def test_tool_error_keeps_problems():
    assert ToolError("a", "b").problems == ("a", "b")
    assert isinstance(ToolError("a"), ValueError)


@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"name": "  "},
        {"description": " "},
        {"name": "echo"},
        {"risk": "critical"},
        {"parameters": {"type": "objekt"}},
        {"parameters": {"type": "string"}},
    ],
)
def test_register_refuses(registry, changes):
    before = registry.specs()
    with pytest.raises(ValueError):
        registry.register(echo_spec(**{"name": "other", **changes}), Recorder())
    assert registry.specs() == before


def test_register_refuses_non_callable(registry):
    with pytest.raises(ValueError):
        registry.register(echo_spec(name="other"), "not callable")
    assert [s.name for s in registry.specs()] == ["echo"]


def test_register_refuses_critical_without_preview(registry):
    with pytest.raises(ValueError):
        registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), Recorder())
    assert [s.name for s in registry.specs()] == ["echo"]
    critical = Recorder()
    critical.preview = "not callable"
    with pytest.raises(ValueError):
        registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), critical)


def test_specs_keep_order_and_are_a_copy(registry):
    registry.register(echo_spec(name="second"), Recorder())
    specs = registry.specs()
    assert [s.name for s in specs] == ["echo", "second"]
    specs.clear()
    assert len(registry.specs()) == 2


def test_risk(registry):
    assert registry.risk("echo") is RiskLevel.READ_ONLY
    assert registry.risk("nope") is None


class Sender:
    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail

    def __call__(self, **arguments):
        self.sent.append(arguments)
        return "sent"

    def preview(self, **arguments):
        if self.fail:
            raise ToolError("no such person")
        return f"send '{arguments['text']}'"


def critical_registry(sender):
    registry = ToolRegistry()
    registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), sender)
    return registry


def test_critical_preview():
    sender = Sender()
    registry = critical_registry(sender)
    assert registry.risk("send") is RiskLevel.CRITICAL
    assert registry.check(call('{"text": "hi"}', name="send")) is None
    assert registry.preview(call('{"text": "hi"}', name="send")) == "send 'hi'"
    assert sender.sent == []


def test_critical_preview_failure_blocks_the_call():
    sender = Sender(fail=True)
    registry = critical_registry(sender)
    result = registry.check(call('{"text": "hi"}', name="send"))
    assert result == ToolResult("c1", "", "no such person")
    assert registry.execute(call('{"text": "hi"}', name="send")) == result
    assert sender.sent == []


def test_each_missing_field_is_reported_once():
    parameters = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        "required": ["a", "b"],
    }
    registry = ToolRegistry()
    registry.register(echo_spec(parameters=parameters), Recorder())
    assert registry.execute(call("{}")).error == "a: missing; b: missing"


class Silent(Exception):
    pass


class BrokenStr(Exception):
    def __str__(self):
        raise RuntimeError("no text")


@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        (RuntimeError(" \n"), "RuntimeError"),
        (ToolError(), "ToolError"),
        (BrokenStr(), "BrokenStr"),
    ],
)
def test_failure_is_never_an_empty_error(exception, expected):
    def boom(**_):
        raise exception

    registry = ToolRegistry()
    registry.register(echo_spec(), boom)
    assert registry.execute(call('{"text": "hi"}')).error == expected


def test_unknown_tool_with_a_long_name_still_lists_known_tools(registry):
    result = registry.execute(call("{}", name="x" * 500))
    assert result.error.endswith("known tools: echo")
    assert "…" in result.error


def test_invisible_character_in_a_key(registry, recorder):
    result = registry.execute(call('{"text": "a", "k\\u202ey": 1}'))
    assert "key 2 holds the invisible character U+202E" in result.error
    assert "\u202e" not in result.error
    nested = ToolRegistry()
    nested.register(
        echo_spec(parameters={"type": "object", "properties": {"o": {"type": "object"}}}),
        recorder,
    )
    result = nested.execute(call('{"o": {"a": 1, "b\\u200b": 2}}'))
    assert "o: key 2 holds the invisible character U+200B" in result.error
    assert "\u200b" not in result.error
    assert recorder.calls == []


@pytest.mark.parametrize("shown", [42, "", "  "])
def test_critical_preview_must_be_text(shown):
    class Odd(Sender):
        def preview(self, **arguments):
            return shown

    sender = Odd()
    registry = critical_registry(sender)
    result = registry.check(call('{"text": "hi"}', name="send"))
    assert result is not None and result.content == "" and "preview" in result.error
    assert registry.execute(call('{"text": "hi"}', name="send")) == result
    assert sender.sent == []


def _raising(exception, where):
    class Tool:
        def __call__(self):
            if where == "run":
                raise exception
            return "ran"

        def preview(self):
            if where == "preview":
                raise exception
            return "effect"

    registry = ToolRegistry()
    parameters = {"type": "object"}
    registry.register(ToolSpec("quit", "Quits.", parameters, RiskLevel.CRITICAL), Tool())
    return registry


@pytest.mark.parametrize("where", ["run", "preview"])
@pytest.mark.parametrize("exception", [SystemExit(3), GeneratorExit()])
def test_a_tool_cannot_stop_the_program(exception, where):
    result = _raising(exception, where).execute(call("{}", name="quit"))
    assert result.call_id == "c1" and result.content == ""
    assert type(exception).__name__ in result.error


@pytest.mark.parametrize("where", ["run", "preview"])
def test_the_person_can_still_interrupt_a_tool(where):
    with pytest.raises(KeyboardInterrupt):
        _raising(KeyboardInterrupt(), where).execute(call("{}", name="quit"))


def test_a_registered_tool_is_listed_as_declared(registry):
    (listed,) = registry.specs()
    assert listed.name == "echo"
    assert listed.description == "Repeats the text."
    assert listed.parameters == ECHO_PARAMETERS
    assert listed.risk is RiskLevel.READ_ONLY
    assert registry.risk("echo") is RiskLevel.READ_ONLY


def test_an_error_whose_text_stops_the_program_is_an_outcome(registry):
    class Unprintable(Exception):
        def __str__(self):
            raise SystemExit(3)

    def tool():
        raise Unprintable

    registry.register(echo_spec(name="odd", parameters={"type": "object"}), tool)
    assert registry.execute(call("{}", name="odd")).error == "Unprintable"


def _plain_registry(fn):
    registry = ToolRegistry()
    registry.register(echo_spec(), fn)
    return registry


def test_lone_surrogates_in_a_result_become_replacement_characters():
    registry = _plain_registry(lambda **_: "caf\udcff \u202e ok\n")
    result = registry.execute(call('{"text": "a"}'))
    assert result.content == "caf\ufffd \u202e ok\n"
    assert result.error is None
    result.content.encode("utf-8")


def test_a_result_without_surrogates_is_unchanged():
    registry = _plain_registry(lambda **_: "caf\u00e9 \U0001f600 ok")
    assert registry.execute(call('{"text": "a"}')).content == "caf\u00e9 \U0001f600 ok"


def test_an_error_with_a_surrogate_still_encodes():
    def fail(**_):
        raise ValueError("bad \udcff")

    result = _plain_registry(fail).execute(call('{"text": "a"}'))
    assert result.error
    result.error.encode("utf-8")


def _critical(**_):
    return "sent"


_critical.preview = lambda **_: "would send"


def _three():
    registry = ToolRegistry()
    registry.register(echo_spec(name="first"), Recorder())
    registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), _critical)
    registry.register(echo_spec(name="last"), Recorder())
    return registry


def test_only_keeps_the_named_tools_in_their_order_and_leaves_the_registry_alone():
    whole = _three()
    some = whole.only(name for name in ["last", "first", "absent"])
    assert [spec.name for spec in some.specs()] == ["first", "last"]
    assert [spec.name for spec in whole.specs()] == ["first", "send", "last"]
    assert whole.execute(call('{"text": "a"}', name="send")).content == "sent"


def test_a_withheld_tool_keeps_its_risk_and_nothing_else():
    some = _three().only(["first"])
    send = call('{"text": "a"}', name="send")
    assert some.risk("send") is RiskLevel.CRITICAL
    assert some.risk("last") is RiskLevel.READ_ONLY
    assert some.risk("absent") is None
    error = "unknown tool send; known tools: first"
    assert some.check(send).error == error
    assert some.execute(send).error == error
    with pytest.raises(ValueError):
        some.preview(send)


def test_the_risk_of_a_withheld_tool_survives_a_second_only():
    none = _three().only(["first"]).only([])
    assert none.specs() == []
    assert none.risk("send") is RiskLevel.CRITICAL
    assert none.risk("first") is RiskLevel.READ_ONLY


def test_a_withheld_name_can_be_registered_again():
    some = _three().only(["first"])
    some.register(echo_spec(name="send"), Recorder())
    assert some.risk("send") is RiskLevel.READ_ONLY
    assert [spec.name for spec in some.specs()] == ["first", "send"]
    assert some.only([]).risk("send") is RiskLevel.READ_ONLY
