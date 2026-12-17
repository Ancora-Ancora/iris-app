"""One JSON-ready valid example per domain schema, shared by the tests."""

from iris.schemas.domain import AgentResponse, Contact, Message, Note, Reminder, Schema

VALID: dict[type[Schema], dict] = {
    Note: {
        "id": "note-1",
        "content": "Buy a plant",
        "tags": ["gifts"],
        "created_at": "2026-01-10T09:00:00+01:00",
    },
    Reminder: {
        "id": "reminder-1",
        "text": "Call Marta",
        "due_at": "2026-12-16T10:00:00+01:00",
        "done": False,
    },
    Contact: {
        "id": "contact-1",
        "name": "Marta",
        "channel": "telegram",
        "address": "@marta",
    },
    Message: {
        "id": "message-1",
        "name": "Marta",
        "channel": "telegram",
        "address": "@marta",
        "text": "Arrivo alle 8",
    },
    AgentResponse: {
        "message": "Va bene, è fatta così",
        "actions": ["create a reminder to call Marta"],
        "needs_approval": False,
    },
}
