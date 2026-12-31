"""The only place that checks and runs tools: arguments are ours to verify, outcomes uniform."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any, Protocol

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError as SchemaValidationError
from pydantic import ValidationError
from pydantic_core import from_json

from iris.harness.problems import describe, duplicate_keys, validation_problems
from iris.schemas.effect import Effect, Shown
from iris.schemas.llm import ToolCall
from iris.schemas.text import invisible, is_blank, text_problem, writable
from iris.schemas.tools import RiskLevel, ToolError, ToolResult, ToolSpec

_TYPE_NAMES = {
    "string": "a string",
    "integer": "an integer",
    "number": "a number",
    "boolean": "true or false",
    "array": "a list",
    "object": "an object",
    "null": "null",
}


def _path(parts: Any) -> str:
    return ".".join(str(part) for part in parts)


def _prefixed(parts: Any, message: str) -> str:
    where = _path(parts)
    return f"{where}: {message}" if where else message


def _type_problem(expected: Any) -> str:
    names = [expected] if isinstance(expected, str) else list(expected)
    return "must be " + " or ".join(_TYPE_NAMES.get(name, str(name)) for name in names)


def _schema_problems(error: SchemaValidationError) -> list[str]:
    path = list(error.absolute_path)
    keyword = error.validator
    if keyword == "required":
        present = error.instance if isinstance(error.instance, dict) else {}
        return [_prefixed(path + [name], "missing") for name in error.validator_value
                if name not in present]
    if keyword == "additionalProperties" and isinstance(error.instance, dict):
        known = error.schema.get("properties", {})
        return [_prefixed(path + [name], "unknown field") for name in error.instance
                if name not in known]
    if keyword == "type":
        return [_prefixed(path, _type_problem(error.validator_value))]
    if keyword == "enum":
        options = ", ".join(str(option) for option in error.validator_value)
        return [_prefixed(path, f"must be one of {options}")]
    return [_prefixed(path, f"does not satisfy {keyword}")]


def _text_problems(value: Any, path: list[Any], blank: Iterable[str] = ()) -> list[str]:
    if isinstance(value, str):
        problem = text_problem(value)
        if len(path) == 1 and path[0] in blank and invisible(value) is None:
            problem = None
        return [_prefixed(path, problem)] if problem else []
    found: list[str] = []
    if isinstance(value, dict):
        for position, (key, item) in enumerate(value.items(), start=1):
            code = invisible(key)
            if code is not None:
                message = f"key {position} holds the invisible character {code}"
                found.append(_prefixed(path, message))
            found += _text_problems(item, path + [key], blank)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += _text_problems(item, path + [index])
    return found


def _refuse_constant(name: str) -> Any:
    raise ValueError(name)


def _decode(raw: str) -> Any:
    return json.loads(raw, parse_constant=_refuse_constant)


def _json_problem(raw: str) -> str:
    """Why the text is not JSON and where, in the words `parse` uses; never the text itself."""
    try:
        from_json(raw.encode("utf-8", "replace"), allow_inf_nan=False)
    except ValueError as exc:
        return f"arguments are not valid JSON: {exc}"
    return "arguments are not valid JSON"


def _arguments_problems(raw: str, validator: Draft202012Validator, blank: Iterable[str]) -> list[str]:
    """Why the raw arguments are refused, in order: duplicates, schema, text."""
    try:
        decoded = _decode(raw)
    except RecursionError:
        return ["arguments are nested too deeply"]
    except ValueError:
        return [_json_problem(raw)]
    if not isinstance(decoded, dict):
        return ["arguments must be a JSON object"]
    problems = [f"duplicate key: {key}" for key in duplicate_keys(raw)]
    schema: list[str] = []
    for error in sorted(validator.iter_errors(decoded), key=lambda e: list(e.absolute_path)):
        schema += _schema_problems(error)
    return problems + list(dict.fromkeys(schema)) + _text_problems(decoded, [], blank)




def _failure(exc: BaseException) -> str:
    if not isinstance(exc, Exception):  # e.g. SystemExit: its text is a bare code
        return f"the tool raised {type(exc).__name__}"
    try:
        if isinstance(exc, ToolError):
            text = describe(exc.problems)
        elif isinstance(exc, ValidationError):
            text = describe(validation_problems(exc))
        else:
            text = describe([str(exc)])
    except KeyboardInterrupt:
        raise
    except BaseException:  # the text of an error is tool code too
        text = ""
    return text or type(exc).__name__


# A Tool may name in `may_be_blank` the arguments whose text may be empty or blank, as that of a
# file; invisible characters are refused all the same.
class Resolving(Protocol):
    """A Tool that says what a call will do before doing it."""

    def resolve(self, **arguments: Any) -> Effect:
        """Changes nothing; raises for a call that cannot succeed."""


Tool = Callable[..., str] | Resolving


@dataclass(frozen=True)
class _Held:
    call: ToolCall  # recognised with `is`: an id may repeat
    effect: Effect
    granted: bool = False


def _resolved(fn: Tool, arguments: dict[str, Any]) -> Effect:
    resolve = getattr(fn, "resolve", None)
    if callable(resolve):
        return resolve(**arguments)
    return Effect(lambda: fn(**arguments))  # type: ignore[operator]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, Tool, Draft202012Validator]] = {}
        self._withheld: dict[str, RiskLevel] = {}
        self._held: _Held | None = None  # that of the last call checked, and of no other

    def register(self, spec: ToolSpec, fn: Tool) -> None:
        """Add a tool; ValueError, and nothing registered, when the declaration is unusable."""
        if not isinstance(spec.name, str) or is_blank(spec.name):
            raise ValueError("a tool needs a name")
        if not isinstance(spec.description, str) or is_blank(spec.description):
            raise ValueError(f"tool {spec.name}: a tool needs a description")
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name}: name already taken")
        if not isinstance(spec.risk, RiskLevel):
            raise ValueError(f"tool {spec.name}: risk must be a RiskLevel")
        if not isinstance(spec.parameters, dict) or spec.parameters.get("type") != "object":
            raise ValueError(f"tool {spec.name}: parameters must be a JSON Schema of an object")
        try:
            Draft202012Validator.check_schema(spec.parameters)
        except SchemaError as exc:
            raise ValueError(f"tool {spec.name}: invalid parameters schema: {exc.message}") from exc
        resolves = callable(getattr(fn, "resolve", None))
        if not (resolves or callable(fn)):
            raise ValueError(f"tool {spec.name}: the function is not callable")
        if spec.risk is RiskLevel.CRITICAL and not resolves:
            raise ValueError(f"tool {spec.name}: a critical tool needs a callable resolve")
        self._tools[spec.name] = (spec, fn, Draft202012Validator(spec.parameters))

    def specs(self) -> list[ToolSpec]:
        return [spec for spec, _, _ in self._tools.values()]

    def only(self, names: Iterable[str]) -> "ToolRegistry":
        """A new registry with those of the names that are here; this one stays as it is."""
        wanted = set(names)
        some = ToolRegistry()
        some._tools = {name: entry for name, entry in self._tools.items() if name in wanted}
        # The risk stays known: what was done with a Tool before it was taken away keeps its weight.
        some._withheld = self._withheld | {
            name: spec.risk for name, (spec, _, _) in self._tools.items() if name not in wanted
        }
        return some

    def risk(self, name: str) -> RiskLevel | None:
        """Also of a tool `only` withheld."""
        entry = self._tools.get(name)
        return entry[0].risk if entry else self._withheld.get(name)

    def check(self, call: ToolCall) -> ToolResult | None:
        """The error outcome that running the call would give before the tool runs, or None.

        A call that passes is resolved and its effect held, in place of any other.
        """
        self._held = None
        entry = self._tools.get(call.name)
        if entry is None:
            known = ", ".join(self._tools) or "none"
            message = describe([f"unknown tool {call.name}", f"known tools: {known}"])
            return self._error(call, message)
        spec, fn, validator = entry
        try:
            problems = _arguments_problems(call.arguments, validator, getattr(fn, "may_be_blank", ()))
        except RecursionError:
            problems = ["arguments are nested too deeply"]
        except Exception:
            problems = ["arguments cannot be checked"]
        if problems:
            return self._error(call, describe(problems))
        try:
            effect = _resolved(fn, _decode(call.arguments))
            if not isinstance(effect, Effect):
                return self._error(call, f"tool {call.name}: resolve gave no effect")
            if spec.risk is RiskLevel.CRITICAL and not isinstance(effect.shown, Shown):
                return self._error(call, f"tool {call.name}: the effect shows nothing")
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # resolve is tool code
            return self._error(call, _failure(exc))
        self._held = _Held(call, effect)
        return None

    @staticmethod
    def _error(call: ToolCall, message: str) -> ToolResult:
        return ToolResult(call.id, "", message)

    def _holding(self, call: ToolCall) -> _Held | None:
        held = self._held
        return held if held is not None and held.call is call else None

    def effect(self, call: ToolCall) -> Effect | None:
        """What the call will do, when it is the one checked last."""
        held = self._holding(call)
        return None if held is None else held.effect

    def grant(self, call: ToolCall) -> None:
        """A person said yes to the call: `execute` runs what a yes runs."""
        held = self._holding(call)
        if held is None:
            raise ValueError(f"tool {call.name}: no effect held for this call")
        self._held = replace(held, granted=True)

    def execute(self, call: ToolCall) -> ToolResult:
        """Run the effect held for the call, or resolve it again, never as approved; one outcome.

        Raises nothing but KeyboardInterrupt: the person can always stop the program.
        """
        approved = False
        try:
            held = self._holding(call)
            if held is None:
                refused = self.check(call)
                if refused is not None:
                    return refused
                held = self._held
            self._held = None  # first: a yes holds for one run, however it ends
            approved = held.granted
            act = held.effect.run
            if approved and held.effect.approved is not None:
                act = held.effect.approved
            output = act()
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            return ToolResult(call.id, "", _failure(exc), approved)
        if not isinstance(output, str):
            problem = f"tool {call.name} returned {type(output).__name__}, not text"
            return ToolResult(call.id, "", problem, approved)
        return ToolResult(call.id, writable(output), None, approved)
