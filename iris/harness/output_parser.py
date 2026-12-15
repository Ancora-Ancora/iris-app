"""Turn the model's raw text into a validated domain object, or into a one-line error."""

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ValidationError

from iris.schemas.domain import Schema
from iris.schemas.llm import Usage

if TYPE_CHECKING:
    from iris.harness.gateway import LLMProvider

logger = logging.getLogger(__name__)

# The whole text is one code block: opening line "```" or "```json", closing "```" at the end.
_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)


def _unfence(text: str) -> str:
    match = _FENCE.fullmatch(text)
    return match.group(1) if match else text


def one_line(text: str) -> str:
    """The text on one line, without control characters: safe to print as an error."""
    printable = "".join(c if c.isprintable() else " " for c in text)
    return " ".join(printable.split())


def parse(raw: str, schema: type[Schema]) -> tuple[object | None, str | None]:
    """Return (instance, None) or (None, error); never raises. The error is one line."""
    try:
        return schema.model_validate_json(_unfence(raw.strip())), None
    except ValidationError as exc:
        problems = []
        for item in exc.errors(include_input=False, include_url=False):
            where = ".".join(str(part) for part in item["loc"])
            problems.append(f"{where}: {item['msg']}" if where else item["msg"])
        return None, one_line("; ".join(problems))
    except Exception as exc:
        return None, one_line(f"{type(exc).__name__}: {exc}")


def schema_instructions(schema: type[Schema]) -> str:
    """Prompt text telling the model to answer with one JSON object matching the schema."""
    json_schema = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return (
        "Reply with exactly one JSON object and nothing else: no text before or after it.\n"
        "It must conform to this JSON Schema. Every field is required, no other field is "
        "allowed, and dates are ISO 8601 with UTC offset.\n"
        f"{json_schema}"
    )


@dataclass(frozen=True)
class Attempt:
    raw: str
    error: str
    usage: Usage
    finish_reason: str


class OutputValidationError(Exception):
    """No attempt produced a valid object; keeps every attempt for diagnosis."""

    def __init__(self, schema_name: str, attempts: Sequence[Attempt]):
        self.schema_name = schema_name
        self.attempts = tuple(attempts)
        self.usage = Usage(
            sum(a.usage.input_tokens for a in self.attempts),
            sum(a.usage.output_tokens for a in self.attempts),
        )
        self.last_error = self.attempts[-1].error
        count = len(self.attempts)
        noun = "attempt" if count == 1 else "attempts"
        finish = self.attempts[-1].finish_reason
        reason = "" if finish == "stop" else f", finish={finish}"
        super().__init__(
            f"no valid {schema_name} after {count} {noun} "
            f"(tokens in={self.usage.input_tokens} out={self.usage.output_tokens}{reason}): "
            f"{self.last_error}"
        )


def _correction(error: str, finish_reason: str) -> str:
    text = (
        f"Your previous answer is not valid: {error}\n"
        "Reply again with the corrected JSON object only."
    )
    if finish_reason == "length":
        text += "\nThe answer was truncated: make it shorter."
    return text


def parse_with_retry(
    provider: "LLMProvider",
    messages: list[dict[str, str]],
    schema: type[Schema],
    max_attempts: int = 2,
) -> BaseModel:
    """Ask the model until its answer validates, telling it what was wrong each time.

    The caller's messages are not modified. Provider failures propagate unchanged.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    conversation = [dict(m) for m in messages]
    attempts: list[Attempt] = []
    for number in range(1, max_attempts + 1):
        response = provider.complete(conversation)
        instance, error = parse(response.content, schema)
        usage = response.usage
        logger.info(
            "attempt %d/%d: %s, tokens in=%d out=%d, finish=%s",
            number,
            max_attempts,
            "valid" if error is None else "invalid",
            usage.input_tokens,
            usage.output_tokens,
            response.finish_reason,
        )
        if error is None:
            return instance
        attempts.append(Attempt(response.content, error, usage, response.finish_reason))
        if number < max_attempts:
            sent = response.content if response.content.strip() else "(empty answer)"
            conversation.append({"role": "assistant", "content": sent})
            conversation.append(
                {"role": "user", "content": _correction(error, response.finish_reason)}
            )
    raise OutputValidationError(schema.__name__, attempts)
