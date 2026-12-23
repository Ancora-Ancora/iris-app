"""send_message: the critical tool; it records a message in the Outbox, never delivers it."""

import json

from iris.harness.problems import one_line
from iris.mock_backend.store import Store
from iris.schemas.domain import Contact
from iris.schemas.tools import RiskLevel, ToolError, ToolSpec

SPEC = ToolSpec(
    name="send_message",
    description=(
        "Sends a message to one contact, found by name. Use channel only to choose between "
        "several entries of the same person. The person approves each message before it is "
        "sent."
    ),
    parameters={
        "type": "object",
        "properties": {
            "to": {"type": "string", "minLength": 1, "description": "The contact's name."},
            "text": {"type": "string", "minLength": 1, "description": "The message's text."},
            "channel": {
                "type": "string",
                "enum": ["email", "telegram", "phone"],
                "description": "Only to choose between entries of the same person.",
            },
        },
        "required": ["to", "text"],
        "additionalProperties": False,
    },
    risk=RiskLevel.CRITICAL,
)


def find_recipient(store: Store, to: str, channel: str | None = None) -> Contact:
    contacts = store.list_contacts()
    if channel is not None:
        contacts = [c for c in contacts if c.channel == channel]
    wanted = to.strip().casefold()
    found = [c for c in contacts if c.name.strip().casefold() == wanted]
    if not found:
        found = [c for c in contacts if wanted in c.name.casefold()]
    if not found:
        where = f" on {channel}" if channel else ""
        raise ToolError(f"no contact matches '{to}'{where}")
    if len(found) > 1:
        names = [f"{one_line(c.name)} ({c.channel})" for c in found]
        raise ToolError(f"several contacts match '{to}': ask which one", *names)
    return found[0]


def effect(store: Store, to: str, text: str, channel: str | None = None) -> tuple[Contact, str]:
    """What a call would really do: the Contact it reaches and the text as the Outbox keeps it.

    What the person is shown and what is sent both come from here.
    """
    return find_recipient(store, to, channel), text.strip()


class _SendMessage:
    def __init__(self, store: Store) -> None:
        self._store = store

    def preview(self, to: str, text: str, channel: str | None = None) -> str:
        contact, text = effect(self._store, to, text, channel)
        head = f"send_message to {one_line(contact.name)}, {contact.channel}, "
        head += one_line(contact.address)
        # Every line of the text gets a bar: none can look like a line of the approval gate.
        return "\n".join([head] + [f"| {line}" for line in text.split("\n")])

    def __call__(self, to: str, text: str, channel: str | None = None) -> str:
        contact, text = effect(self._store, to, text, channel)
        message = self._store.add_message(contact.id, text)
        sent = {"simulated": True, "sent": message.model_dump(mode="json")}
        return json.dumps(sent, ensure_ascii=False)


def make(store: Store) -> _SendMessage:
    return _SendMessage(store)
