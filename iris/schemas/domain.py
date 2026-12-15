"""Strict domain schemas: what the model's text must become before the program uses it."""

import re
from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
)


class Schema(BaseModel):
    """Base of every domain schema: strict types, no extra fields, immutable, no defaults."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


# `fromisoformat` also takes any character in place of "T", and an offset with seconds. A missing
# offset passes here: AwareDatetime reports it with its own message.
_ISO_SHAPE = re.compile(r"[0-9W-]+T[0-9:.,]+(?:Z|[+-][0-9]{2}(?::?[0-9]{2})?)?")


def _parse_iso(value: object, info: ValidationInfo) -> object:
    """Strict mode alone would also accept a numeric string as a timestamp."""
    if info.mode == "json" and isinstance(value, str):
        try:
            if not _ISO_SHAPE.fullmatch(value):
                raise ValueError
            return datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("not an ISO 8601 date and time") from None
    return value


Instant = Annotated[
    AwareDatetime,
    BeforeValidator(_parse_iso),
    Field(description="ISO 8601 date and time with UTC offset, e.g. 2026-01-20T10:00:00+01:00"),
]


class Note(Schema):
    id: Text
    content: Text
    tags: list[Text]
    created_at: Instant


class Reminder(Schema):
    id: Text
    text: Text
    due_at: Instant
    done: bool


class Contact(Schema):
    id: Text
    name: Text
    channel: Literal["email", "telegram", "phone"]
    address: Text


class AgentResponse(Schema):
    message: Text = Field(description="what to say to the person")
    actions: list[Text] = Field(
        description="actions you propose, one sentence each; proposed, never already done; "
        "empty list if none"
    )
    needs_approval: bool = Field(
        description="true if any proposed action is critical, such as sending a message to "
        "someone or anything hard to undo"
    )
