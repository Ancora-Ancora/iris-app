"""Turn the model's raw text into a validated domain object, or into a one-line error."""

import json
import re

from pydantic import ValidationError

from iris.schemas.domain import Schema

# The whole text is one code block: opening line "```" or "```json", closing "```" at the end.
_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL | re.IGNORECASE)


def _unfence(text: str) -> str:
    match = _FENCE.fullmatch(text)
    return match.group(1) if match else text


def _one_line(text: str) -> str:
    return " ".join(text.split())


def parse(raw: str, schema: type[Schema]) -> tuple[object | None, str | None]:
    """Return (instance, None) or (None, error); never raises. The error is one line."""
    try:
        return schema.model_validate_json(_unfence(raw.strip())), None
    except ValidationError as exc:
        problems = []
        for item in exc.errors(include_input=False, include_url=False):
            where = ".".join(str(part) for part in item["loc"])
            problems.append(f"{where}: {item['msg']}" if where else item["msg"])
        return None, _one_line("; ".join(problems))
    except Exception as exc:
        return None, _one_line(f"{type(exc).__name__}: {exc}")


def schema_instructions(schema: type[Schema]) -> str:
    """Prompt text telling the model to answer with one JSON object matching the schema."""
    json_schema = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    return (
        "Reply with exactly one JSON object and nothing else: no text before or after it.\n"
        "It must conform to this JSON Schema. Every field is required, no other field is "
        "allowed, and dates are ISO 8601 with UTC offset.\n"
        f"{json_schema}"
    )
