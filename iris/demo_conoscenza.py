"""Demo of the search in documents: no key, no network, a simulated model and simulated embeddings.

    python -m iris.demo_conoscenza             # the three below
    python -m iris.demo_conoscenza citazione   # an answer with a citation that holds, and one made up
    python -m iris.demo_conoscenza assente     # a question the documents do not answer
    python -m iris.demo_conoscenza versioni    # two versions of a document, with and without a date limit
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from datetime import date
from pathlib import Path

from iris.effects import turn_line
from iris.gates.approval import ApprovalGate, deny_all
from iris.harness.context_archive import ContextArchive
from iris.harness.context_manager import ContextManager
from iris.harness.loop import AgentLoop
from iris.harness.scripted import ScriptedProvider, answer, calls
from iris.mock_backend.store import Store
from iris.rag.citations import source_lines
from iris.rag.index import DocumentIndex
from iris.rag.ingest import ingest
from iris.rag.retriever import Retriever
from iris.rag.scripted import WordEmbeddings
from iris.schemas.context import ContextPolicy
from iris.schemas.llm import LLMResponse
from iris.tools import build_registry

_DOCUMENTS = {
    "casa-2023.md": "---\ndate: 2023-02-01\n---\nRegole per lavorare da casa: due giorni a settimana, dopo sei mesi.",
    "casa-2025.md": "---\ndate: 2025-03-10\n---\nRegole per lavorare da casa: tre giorni a settimana, da subito.",
    "mensa.md": "La mensa è aperta dalle 12 alle 14 e resta chiusa in agosto.",
}
_MIN_SCORE = 0.3


def _pursue(retriever: Retriever, request: str, *steps: LLMResponse) -> None:
    archive = ContextArchive()
    registry = build_registry(Store(), archive, retriever=retriever)
    context = ContextManager("You are IRIS.", ContextPolicy(), archive, risk=registry.risk)
    run = AgentLoop(ScriptedProvider(steps), registry, ApprovalGate(registry, deny_all), context).run(request)
    print(f"request: {request}")
    for turn in run.turns:
        print(turn_line(turn))
    print(f"answer: {run.final_message}")
    print("\n".join(source_lines(run.final_message or "", [run])) or "no citations")


def _citation(retriever: Retriever) -> None:
    print("=== the program checks each citation: the second is made up")
    _pursue(
        retriever,
        "A che ora apre la mensa?",
        calls(("search_docs", {"query": "quando è aperta la mensa"})),
        answer("Alle 12: «aperta dalle 12 alle 14» [mensa.md#0]. La domenica no: «chiusa la domenica» [mensa.md#0]."),
    )


def _absent(retriever: Retriever) -> None:
    print("=== nothing is similar enough: the tool tells the model to say so")
    query = "ricetta della paella valenciana"
    print(f"segments with a score of at least {_MIN_SCORE}: {len(retriever.search(query))}")
    _pursue(
        retriever,
        "Come si fa la paella?",
        calls(("search_docs", {"query": query})),
        answer("Nei tuoi documenti non c'è."),
    )


def _versions(retriever: Retriever) -> None:
    query = "regole per lavorare da casa"
    print("=== two versions of the same rules")
    for after in (None, date(2024, 1, 1)):
        print("no date limit" if after is None else f"after {after}")
        for chunk in retriever.search(query, after=after):
            print(f"  {chunk.id}, {chunk.date}, score {chunk.score:.2f}: {chunk.content}")
    _pursue(
        retriever,
        "Quanti giorni posso lavorare da casa?",
        calls(("search_docs", {"query": query})),
        answer("Tre: «tre giorni a settimana» [casa-2025.md#0]. Erano due fino al 2025, per le regole del 2023."),
    )


_SCENES = {"citazione": _citation, "assente": _absent, "versioni": _versions}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iris.demo_conoscenza", description="Search in documents. No key needed.")
    parser.add_argument("scene", nargs="?", choices=_SCENES, help="only this one")
    scene = parser.parse_args(argv).scene
    with tempfile.TemporaryDirectory(prefix="iris-demo-") as name:
        folder, embeddings = Path(name), WordEmbeddings()
        for document, text in _DOCUMENTS.items():
            (folder / document).write_text(text, encoding="utf-8")
        index = DocumentIndex(folder / "index", embeddings.name)
        try:
            report = ingest([str(folder / d) for d in _DOCUMENTS], index=index, embeddings=embeddings, root=folder)
            print(f"{report.indexed_files} documents indexed, {report.indexed_chunks} segments")
            for show in [_SCENES[scene]] if scene else _SCENES.values():
                print()
                show(Retriever(index, embeddings, _MIN_SCORE))
        finally:
            index.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
