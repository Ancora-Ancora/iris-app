"""Demo of the memory: no key, no network, a simulated model.

    python -m iris.demo_memoria            # three Conversations, each as a new program
    python -m iris.demo_memoria selettiva  # forty Memories, and what a limit saves
    python -m iris.demo_memoria utenti     # two Owners who do not see each other
    python -m iris.demo_memoria ripresa    # a Conversation saved, and taken up again after a restart
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from iris.effects import turn_line
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database
from iris.harness.gateway import LLMProvider
from iris.harness.loop import AgentLoop
from iris.harness.memory import MemoryStore
from iris.harness.now import local_now
from iris.harness.scripted import answer, calls
from iris.harness.state_manager import StateManager
from iris.harness.tokens import estimate
from iris.mock_backend.sqlite_store import SqliteStore
from iris.schemas.context import PROFILE_MARK, ContextPolicy, Message
from iris.schemas.llm import LLMResponse
from iris.schemas.memory import MemoryEntry, SessionState
from iris.schemas.tools import ToolError
from iris.tools import build_registry, read_archive

_MODES = ("selettiva", "utenti", "ripresa")
_Messages = list[dict[str, Any]]


class _SimulatedModel(LLMProvider):
    """Each step answers from the messages it receives, as a model would."""

    def __init__(self, *steps: Callable[[_Messages], LLMResponse]) -> None:
        self._steps = list(steps)

    def complete(self, messages: _Messages, tools: list[dict] | None = None) -> LLMResponse:
        return self._steps.pop(0)(messages)


def _city(messages: _Messages) -> str:
    """What the Profile in the request says of the city; the model has no other way to know it."""
    for message in messages:
        if message["content"].startswith(PROFILE_MARK):
            for line in message["content"].splitlines():
                if line.startswith("preference: città = "):
                    return line.split(" = ", 1)[1]
    return "una città che non conosco"


def _last_result(messages: _Messages) -> str:
    return next(m["content"] for m in reversed(messages) if m["role"] == "tool")


def _converse(path: Path, title: str, request: str, *steps: Callable[[_Messages], LLMResponse]) -> None:
    """One Conversation of a program that starts now: only the file comes from the others."""
    print(f"\n=== conversation {title}")
    db = Database(path)
    memory = MemoryStore(db)
    policy = ContextPolicy()
    archive = ContextArchive(policy.max_tool_result_tokens)
    registry = build_registry(SqliteStore(db, memory.user_id), archive, memory)
    print("profile in the first request: " + (", ".join(memory.profile_lines()) or "none"))
    context = ContextManager("You are IRIS.", policy, archive, profile=memory.profile_text)
    loop = AgentLoop(
        _SimulatedModel(*steps),
        registry,
        ApprovalGate(registry, deny_all),
        context,
        on_turn=lambda turn: print(turn_line(turn)),
    )
    print(f"you: {request}")
    print(f"IRIS: {loop.run(request).final_message}")
    db.close()


def _three_conversations(path: Path) -> None:
    _converse(
        path,
        "1: something to remember",
        "Vivo a Valencia, sono vegana, e il 3 marzo ho la dentista alle 15.",
        lambda _: calls(
            ("update_profile", {"preferences": {"città": "Valencia", "dieta": "vegana"}}),
            ("remember", {"content": "Visita dalla dentista il 3 marzo alle 15", "kind": "event"}),
        ),
        lambda _: answer("Me lo ricorderò."),
    )
    _converse(
        path,
        "2: the Profile is already there",
        "Dove posso andare a correre?",
        lambda messages: answer(f"A {_city(messages)}, lungo il fiume."),
    )
    _converse(
        path,
        "3: a Memory, looked up only when needed",
        "Quando ho la dentista?",
        lambda _: calls(("recall", {"query": "visita dentista", "k": 3})),
        lambda messages: answer(f"Ho trovato: {_last_result(messages)}"),
    )
    print(f"\nRead the file with any SQLite client, e.g.:\n  sqlite3 {path} 'SELECT * FROM memories'")


def _selective(path: Path) -> None:
    memory = MemoryStore(Database(path))
    now = local_now()
    for day in range(40):
        topic = "Visita dalla dentista" if day % 4 == 0 else "Spesa al mercato con Marta"
        when = now - timedelta(days=day)
        content = f"{topic}, {when:%Y-%m-%d}: tutto bene, dettagli numero {day}."
        memory.remember(MemoryEntry(content=content, kind="event", source="demo", created_at=when))
    everything = "\n".join(entry.content for entry in memory.all())
    found = memory.recall("dentista", 3)
    limited = "\n".join(entry.content for entry in found)
    print(f"all 40 memories in the context: about {estimate(everything)} tokens")
    print(f"recall of dentista, at most 3: about {estimate(limited)} tokens")
    for entry in found:
        print(f"  - {entry.content} (relevance {entry.relevance:.2f})")
    other = memory.recall("orari della farmacia", 3)
    print(f"recall of orari della farmacia: {[e.content for e in other] or 'nothing found'}")


def _two_owners(path: Path) -> None:
    memory = MemoryStore(Database(path))
    a, b = memory.for_user("A"), memory.for_user("B")
    a.update_profile("A", {"preferences": {"città": "Roma"}})
    a.remember(MemoryEntry(content="Cena con Carlo venerdì", kind="event", source="demo"))
    print(f"A's profile, read by A: {', '.join(a.profile_lines())}")
    found = b.recall("cena Carlo")
    print(f"B recalls A's words: {[e.content for e in found] or 'nothing found'}")
    try:
        b.get_profile("A")
    except PermissionError as error:
        print(f"B asks for A's profile: PermissionError: {error}")


def _resumed(path: Path) -> None:
    before = StateManager(Database(path))
    listing = "\n".join(f"aisle {n}: nothing of interest" for n in range(60)) + "\nthe code is 4471"
    ref = before.archive("spesa").save(listing, "tool_result")
    messages = [
        Message("user", "Che codice ha il magazzino?"),
        Message("assistant", f"È in fondo all'elenco che ho messo da parte ({ref})."),
    ]
    before.save(SessionState("spesa", messages))
    print(f"saved as spesa: {len(messages)} messages, 1 archived text ({ref})")

    print("\n=== the program starts again")
    after = StateManager(Database(path))
    for message in after.load("spesa").messages:
        print(f"{message.role}: {message.content}")
    print(f"read_archive({ref}, offset=60): {read_archive.make(after.archive('spesa'))(ref, 60, 5)}")

    print("\n=== a new Conversation")
    print(f"messages: {after.load('nuova') or 'none'}")
    try:
        read_archive.make(after.archive("nuova"))(ref)
    except ToolError as error:
        print(f"read_archive({ref}): {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iris.demo_memoria", description="Demo of the memory.")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=_MODES,
        help="selettiva: what a limit saves; utenti: two Owners; ripresa: a saved Conversation; nothing: three Conversations",
    )
    args = parser.parse_args(argv)
    path = Path(tempfile.mkdtemp(prefix="iris-demo-")) / "iris.sqlite3"
    print("The model is simulated: no key and no network.")
    print(f"file: {path}")
    scenario = {"selettiva": _selective, "utenti": _two_owners, "ripresa": _resumed}.get(args.mode, _three_conversations)
    scenario(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
