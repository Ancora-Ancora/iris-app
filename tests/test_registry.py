import json

import pytest
from pydantic import BaseModel, ValidationError

from iris.schemas.effect import Effect, Shown
from iris.mock_backend.store import Store
from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel, ToolError, ToolResult, ToolSpec
from iris.tools import build_registry, files
from iris.tools.registry import ToolRegistry
from iris.workspace.workspace import Workspace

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


def test_register_refuses_critical_without_resolve(registry):
    with pytest.raises(ValueError):
        registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), Recorder())
    assert [s.name for s in registry.specs()] == ["echo"]
    critical = Recorder()
    critical.resolve = "not callable"
    with pytest.raises(ValueError):
        registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), critical)


def test_register_takes_a_tool_that_only_resolves(registry):
    registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), Sender())
    assert registry.execute(call('{"text": "hi"}', name="send")).content == "ran"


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
    """A Tool that resolves: it counts what was resolved and which of its two actions ran."""

    def __init__(self, fail=False, approved=True):
        self.ran = []
        self.resolved = 0
        self.fail = fail
        self.approved = approved

    def resolve(self, **arguments):
        self.resolved += 1
        if self.fail:
            raise ToolError("no such person")

        def act(how):
            self.ran.append(how)
            return how

        return Effect(
            lambda: act("ran"),
            Shown("send", text=arguments["text"]),
            (lambda: act("approved")) if self.approved else None,
        )


def critical_registry(sender):
    registry = ToolRegistry()
    registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), sender)
    return registry


def send():
    return call('{"text": "hi"}', name="send")


def test_a_call_is_resolved_once_for_check_effect_and_execute():
    sender = Sender()
    registry = critical_registry(sender)
    one = send()
    assert registry.risk("send") is RiskLevel.CRITICAL
    assert registry.check(one) is None
    assert registry.effect(one).shown == Shown("send", text="hi")
    assert sender.ran == []
    registry.execute(one)
    assert sender.resolved == 1


def test_a_granted_call_runs_what_a_yes_runs():
    sender = Sender()
    registry = critical_registry(sender)
    one = send()
    registry.check(one)
    registry.grant(one)
    assert registry.execute(one) == ToolResult("c1", "approved", None, approved=True)


def test_a_call_not_granted_runs_what_needs_no_yes():
    sender = Sender()
    registry = critical_registry(sender)
    one = send()
    registry.check(one)
    assert registry.execute(one) == ToolResult("c1", "ran", None)


def test_without_an_approved_action_a_yes_runs_the_only_one():
    registry = critical_registry(Sender(approved=False))
    one = send()
    registry.check(one)
    registry.grant(one)
    assert registry.execute(one) == ToolResult("c1", "ran", None, approved=True)


def test_a_yes_holds_for_that_call_and_not_for_one_like_it():
    sender = Sender()
    registry = critical_registry(sender)
    first, second = send(), send()
    assert first == second and first is not second
    registry.check(first)
    registry.grant(first)
    assert registry.effect(second) is None
    assert registry.execute(second) == ToolResult("c1", "ran", None)
    assert sender.resolved == 2


def test_a_call_never_checked_is_resolved_and_not_granted():
    sender = Sender()
    registry = critical_registry(sender)
    one = send()
    with pytest.raises(ValueError):
        registry.grant(one)
    assert registry.execute(one) == ToolResult("c1", "ran", None)
    assert sender.resolved == 1


def test_a_grant_does_not_outlive_execute():
    sender = Sender()
    registry = critical_registry(sender)
    one = send()
    registry.check(one)
    registry.grant(one)
    registry.execute(one)
    assert registry.effect(one) is None
    with pytest.raises(ValueError):
        registry.grant(one)
    registry.execute(one)
    assert sender.ran == ["approved", "ran"]


def test_a_grant_does_not_outlive_another_check():
    sender = Sender()
    registry = critical_registry(sender)
    one = send()
    registry.check(one)
    registry.grant(one)
    registry.check(one)
    registry.execute(one)
    assert sender.ran == ["ran"]


def test_a_check_that_fails_empties_what_is_held():
    registry = critical_registry(Sender())
    one = send()
    registry.check(one)
    assert registry.check(call("{}", name="send")) is not None
    assert registry.effect(one) is None
    with pytest.raises(ValueError):
        registry.grant(one)


def test_only_gives_a_registry_that_holds_nothing():
    registry = critical_registry(Sender())
    one = send()
    registry.check(one)
    some = registry.only(["send"])
    assert some.effect(one) is None
    with pytest.raises(ValueError):
        some.grant(one)


def test_a_resolve_that_fails_blocks_the_call():
    sender = Sender(fail=True)
    registry = critical_registry(sender)
    one = send()
    result = registry.check(one)
    assert result == ToolResult("c1", "", "no such person")
    assert registry.effect(one) is None
    assert registry.execute(one) == result
    assert sender.ran == []


def test_an_action_that_fails_after_a_yes_still_says_it_was_approved():
    def fail():
        raise ToolError("gone")

    class Tool:
        def resolve(self, **_):
            return Effect(lambda: "ran", Shown("send"), fail)

    registry = critical_registry(Tool())
    one = send()
    registry.check(one)
    registry.grant(one)
    assert registry.execute(one) == ToolResult("c1", "", "gone", approved=True)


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


@pytest.mark.parametrize("effect", [
    Effect(lambda: "ran"), Effect(lambda: "ran", "send it"), "send it", None,
])  # fmt: skip
def test_a_critical_effect_must_show_something(effect):
    class Odd:
        def resolve(self, **_):
            return effect

    registry = critical_registry(Odd())
    result = registry.check(send())
    assert result is not None and result.content == "" and "send" in result.error
    assert registry.execute(send()) == result


def _raising(exception, where):
    class Tool:
        def resolve(self):
            if where == "resolve":
                raise exception

            def run():
                raise exception

            return Effect(run, Shown("quit"))

    registry = ToolRegistry()
    parameters = {"type": "object"}
    registry.register(ToolSpec("quit", "Quits.", parameters, RiskLevel.CRITICAL), Tool())
    return registry


@pytest.mark.parametrize("where", ["run", "resolve"])
@pytest.mark.parametrize("exception", [SystemExit(3), GeneratorExit()])
def test_a_tool_cannot_stop_the_program(exception, where):
    result = _raising(exception, where).execute(call("{}", name="quit"))
    assert result.call_id == "c1" and result.content == ""
    assert type(exception).__name__ in result.error


@pytest.mark.parametrize("where", ["run", "resolve"])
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


class _Critical:
    def resolve(self, **_):
        return Effect(lambda: "sent", Shown("send"))


def _three():
    registry = ToolRegistry()
    registry.register(echo_spec(name="first"), Recorder())
    registry.register(echo_spec(name="send", risk=RiskLevel.CRITICAL), _Critical())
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
    assert some.effect(send) is None
    with pytest.raises(ValueError):
        some.grant(send)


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


def test_blank_content_of_a_file(tmp_path):
    registry = build_registry(Store())
    for spec, fn in files.make(Workspace.for_user("a", root=tmp_path)):
        registry.register(spec, fn)

    assert registry.check(ToolCall("1", "write_file", '{"path": "a.md", "content": ""}')) is None
    refused = registry.check(ToolCall("2", "save_note", '{"content": " "}'))
    assert "no visible character" in refused.error
