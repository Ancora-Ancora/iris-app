"""What IRIS keeps of a person: Memories and the Profile."""

import uuid
from datetime import datetime, timezone

from pydantic import Field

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
