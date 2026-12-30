"""The tools of IRIS and the registry that holds them."""

from collections.abc import Callable

from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database
from iris.harness.memory import MemoryStore
from iris.mock_backend.store import Store
from iris.rag.retriever import Retriever
from iris.tools import (
    documents,
    read_archive,
    read_document,
    recall,
    remember,
    save_note,
    search_docs,
    search_web,
    send_message,
    set_reminder,
    update_profile,
)
from iris.schemas.tools import ToolSpec
from iris.tools.registry import ToolRegistry

# What a Mode can list. read_archive and load_skill are not listed: they come with what they read.
KNOWN_TOOLS: frozenset[str] = frozenset(
    module.SPEC.name
    for module in (
        recall,
        search_web,
        save_note,
        set_reminder,
        send_message,
        read_document,
        documents,
        remember,
        update_profile,
        search_docs,
    )
)


def build_registry(
    store: Store,
    archive: ContextArchive | None = None,
    memory: MemoryStore | None = None,
    retriever: Retriever | None = None,
    web: tuple[ToolSpec, Callable[..., str]] | None = None,
    reader: Callable[..., str] | None = None,
    writer: Callable[..., str] | None = None,
) -> ToolRegistry:
    """A registry with the five tools on the given store.

    With an archive also read_archive; with a memory also remember and update_profile; with
    a retriever also search_docs; with a `reader`, made by read_document, also that one; with
    a `writer`, made by documents, also crea_documento. Without a memory recall has nothing to
    find. `web` is the real search, in place of the simulated one.
    """
    registry = ToolRegistry()
    known = memory if memory is not None else MemoryStore(Database())
    registry.register(recall.SPEC, recall.make(known))
    registry.register(*(web or (search_web.SPEC, search_web.make(store))))
    for module in (save_note, set_reminder, send_message):
        registry.register(module.SPEC, module.make(store))
    if archive is not None:
        registry.register(read_archive.SPEC, read_archive.make(archive))
    if reader is not None:
        registry.register(read_document.SPEC, reader)
    if writer is not None:
        registry.register(documents.SPEC, writer)
    if memory is not None:
        registry.register(remember.SPEC, remember.make(memory))
        registry.register(update_profile.SPEC, update_profile.make(memory))
    if retriever is not None:
        registry.register(search_docs.SPEC, search_docs.make(retriever))
    return registry
