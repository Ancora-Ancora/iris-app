"""Demo of the two Modes: no key, no network, a scripted model, nothing read or written of the person.

    python -m iris.demo_modi    # the same two requests in the personal and in the professional Mode

What is shown of each request is taken from what the scripted model received.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from iris.config import Settings, context_policy, load_settings
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.database import Database
from iris.harness.loop import AgentLoop
from iris.harness.memory import MemoryStore
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.tokens import message_tokens, tools_tokens
from iris.mock_backend.store import Store
from iris.modes import Mode, open_mode
from iris.run_output import context_log
from iris.schemas.context import Message
from iris.schemas.llm import LLMResponse
from iris.skills import Skill
from iris.tools import build_registry

# Each request, with the Skill the scripted model loads for it in each Mode.
_REQUESTS = (
    (
        "Oggi con Marta e Luca abbiamo deciso che si parte venerdì: scrivi il resoconto.",
        {"personal": "journal", "professional": "meeting-notes"},
    ),
    ("Che differenza c'è tra un preventivo e una fattura?", {}),
)
_MODES = ("personal", "professional")


def _requests(settings: Settings, mode: Mode, prompt: str, request: str, steps: list[LLMResponse]):
    """What the scripted model receives while `request` is pursued with `prompt` and the Tools of `mode`."""
    archive = ContextArchive()
    registry = mode.equip(build_registry(Store(), archive, MemoryStore(Database())))
    context = ContextManager(prompt, context_policy(settings), archive, risk=registry.risk)
    provider = ScriptedProvider(steps)
    loop = AgentLoop(provider, registry, ApprovalGate(registry, deny_all), context)
    with context_log(False):
        loop.run(request)
    return provider.requests


def _tokens(request: tuple[list[dict], list[dict] | None]) -> int:
    messages, tools = request
    return sum(message_tokens(Message(m["role"], m["content"])) for m in messages) + tools_tokens(tools or [])


def _whole(skill: Skill) -> str:
    parts = [f"## Skill: {skill.name}", skill.description, skill.instructions]
    parts += [f"### {name}\n\n{text}" for name, text in skill.resources.items()]
    return "\n\n".join(parts)


def _show(settings: Settings, name: str, request: str, skill: str | None) -> None:
    mode = open_mode(settings, name)
    steps = [calls(("load_skill", {"name": skill}))] if skill else []
    requests = _requests(settings, mode, mode.prompt, request, [*steps, answer("Fatto.")])

    system = requests[0][0][0]["content"]
    identity, _, listed = system.partition("\n## Skills\n")
    tone = identity.split("## Tone\n", 1)[1].strip().splitlines()[0]
    named = [line[2:].split(":", 1)[0] for line in listed.splitlines() if line.startswith("- ")]
    loaded = [
        known.name
        for known in mode.skills
        if any(m["role"] == "tool" and known.instructions in m["content"] for m in requests[-1][0])
    ]

    # The other way to give the same Skills: all of them in the prompt, and nothing to load.
    bare = open_mode(settings, name, skills=False)
    prompt = "\n\n".join([bare.prompt, *map(_whole, mode.skills)])
    whole = _requests(settings, bare, prompt, request, [answer("Fatto.")])

    print(f"request: {request}")
    print(f"  mode: {mode.name}")
    print(f"  identity: {mode.identity_label}")
    print(f"  tone: {tone}")
    print(f"  skills named: {', '.join(named) or 'none'}")
    print(f"  skill loaded: {', '.join(loaded) or 'none'}")
    print(
        f"  tokens of the first request: {_tokens(requests[0])} with the names alone, "
        f"{_tokens(whole[0])} with every skill whole"
    )
    print()


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="iris.demo_modi", description="Demo of the two Modes with a scripted model."
    ).parse_args(argv)
    # No environment and no .env: the two Modes that ship, as they ship.
    settings = load_settings(environ={}, env_file=Path(os.devnull))
    for name in _MODES:
        for request, loads in _REQUESTS:
            _show(settings, name, request, loads.get(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
