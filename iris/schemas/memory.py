"""What IRIS keeps of a person: Memories, the Profile and saved Conversations."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydantic import Field

from iris.schemas.context import Message
from iris.schemas.domain import Instant, Schema, Text


class MemoryEntry(Schema):
    """One Memory; `relevance` is given by Recall, for the query asked."""

    id: Text = Field(default_factory=lambda: uuid.uuid4().hex)
    content: Text
    kind: Text
    source: Text
    created_at: Instant = Field(default_factory=lambda: datetime.now(timezone.utc).replace(microsecond=0))
    relevance: float = 0.0


class UserProfile(Schema):
    user_id: Text
    preferences: dict[Text, Text] = {}
    known_people: dict[Text, Text] = {}
    stable_facts: list[Text] = []
    updated_at: Instant | None = None  # None until something is written


@dataclass(frozen=True)
class SessionState:
    """The messages of a saved Conversation, as they stand in its Context."""

    session_id: str
    messages: list[Message] = field(default_factory=list)
    updated_at: datetime | None = None  # given when it is saved
