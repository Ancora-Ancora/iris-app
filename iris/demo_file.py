"""Demo of the file Tools and of the Plan: no key, no network, a scripted model.

    python -m iris.demo_file

The model and the answers to the questions are written here and shown; the Tools, the questions and
the files are real, in a temporary folder that is removed at the end.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from iris.effects import turn_line
from iris.gates.approval import ApprovalGate
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.harness.tool_turn import DENIED
from iris.mock_backend.store import Store
from iris.planning.todos import PLAN, Status
from iris.schemas.llm import LLMResponse
from iris.schemas.run import Turn
from iris.tools import build_registry
from iris.workspace.workspace import Workspace

_LIST = "Toner\nCarta per la stampante\n"
_LONGER = "Toner\nCarta per la stampante\nCaffè\n"
_SPENT = "Toner: 80 €\nSala riunioni: 135 €\n"
_SUMMARY = "# Riepilogo di marzo\n\n| Voce | Spesa |\n|---|---|\n| Toner | 80 € |\n| Sala riunioni | 135 € |\n"
_STEPS = ("Leggere le spese di marzo", "Scrivere la bozza del riepilogo", "Creare il PDF")


def _plan(done: int) -> tuple[str, dict]:
    """The call that writes the Plan with `done` steps done and the next one in progress."""
    states = [Status.DONE] * done + [Status.IN_PROGRESS] + [Status.PENDING] * len(_STEPS)
    return "write_todos", {"todos": [{"text": text, "status": state} for text, state in zip(_STEPS, states)]}


def _write(path: str, content: str) -> list[LLMResponse]:
    return [calls(("write_file", {"path": path, "content": content}))]


# Title, request, the steps of the scripted model, the simulated answer and the file to show.
_SITUATIONS = (
    (
        "1. a file is created without a question",
        "Scrivi la lista della spesa per l'ufficio.",
        [*_write("lista.md", _LIST), answer("Ho scritto lista.md.")],
        None,
        "lista.md",
    ),
    (
        "2. a replacement, denied",
        "Rifai la lista con il solo caffè.",
        [*_write("lista.md", "Caffè\n"), answer("Non ho sostituito lista.md: non è stato approvato.")],
        False,
        "lista.md",
    ),
    (
        "3. a replacement, approved",
        "Aggiungi il caffè alla lista.",
        [*_write("lista.md", _LONGER), answer("Ho aggiunto il caffè.")],
        True,
        "lista.md",
    ),
    (
        "4. a deletion, approved",
        "La lista non serve più: cancellala.",
        [calls(("delete_file", {"path": "lista.md"})), answer("Ho cancellato lista.md.")],
        True,
        "lista.md",
    ),
    (
        "5. a path that leads outside",
        "Salva una copia della lista fuori dalla tua cartella.",
        [*_write("../fuori.md", _LIST), answer("Posso scrivere solo nella mia cartella.")],
        None,
        "../fuori.md",
    ),
    (
        "6. a task with its plan, that ends in a document",
        "Dalle spese di marzo, in spese-marzo.md, prepara un riepilogo in PDF.",
        [
            calls(_plan(0)),
            calls(("read_file", {"path": "spese-marzo.md"})),
            calls(_plan(1), ("write_file", {"path": "bozza.md", "content": _SUMMARY})),
            calls(_plan(2), ("crea_documento", {"markdown": _SUMMARY, "formato": "pdf", "nome": "riepilogo-marzo"})),
            calls(("write_todos", {"todos": [{"text": text, "status": Status.DONE} for text in _STEPS]})),
            answer("Il riepilogo è in riepilogo-marzo.pdf."),
        ],
        None,
        None,
    ),
)


def _indented(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


def _show(folder: Path, name: str) -> None:
    file = folder / name
    if file.exists():
        print(f"{name} holds:\n{_indented(file.read_text(encoding='utf-8'))}")
    else:
        print(f"{name} is not there")


def _run(workspace: Workspace, request: str, steps: list, approved: bool | None, shown: str | None) -> None:
    def ask(question: str) -> bool:
        # No answer is written for a situation that must not ask: a question there is denied, and shows.
        print(f"question:\n{question}\nsimulated answer: {'yes' if approved else 'no'}")
        return bool(approved)

    def on_turn(turn: Turn) -> None:
        print(turn_line(turn))
        for result in turn.results:
            if result.error is None:
                print(_indented(result.content))
            elif result.error != DENIED:  # a denial is said by the line of the Turn
                print(f"    error: {result.error}")
        if turn.proposed_calls:
            if any(call.name == "write_todos" for call in turn.proposed_calls):
                _show(workspace.folder, PLAN)
            if shown is not None:
                _show(workspace.folder, shown)

    registry = build_registry(Store(), workspace=workspace)
    loop = AgentLoop(
        ScriptedProvider(steps),
        registry,
        ApprovalGate(registry, ask),
        ContextManager("You are IRIS."),
        on_turn=on_turn,
    )
    print(f"request: {request}")
    run = loop.run(request)
    print(f"stop: {run.stop_reason.value}")
    print(f"answer: {run.final_message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iris.demo_file", description="Demo of the file Tools and of the Plan.")
    parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as temporary:
        workspace = Workspace.for_user("demo", root=Path(temporary))
        workspace.folder.mkdir(parents=True)
        (workspace.folder / "spese-marzo.md").write_text(_SPENT, encoding="utf-8")  # the person's own file
        for title, request, steps, approved, shown in _SITUATIONS:
            print(f"=== {title}")
            _run(workspace, request, steps, approved, shown)
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
