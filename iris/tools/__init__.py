"""The tools of IRIS and the registry that holds them."""

from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database
from iris.harness.memory import MemoryStore
from iris.mock_backend.store import Store
from iris.rag.retriever import Retriever
from iris.tools import (
    read_archive,
    recall,
    remember,
    save_note,
    search_docs,
    search_web,
    send_message,
    set_reminder,
    update_profile,
)
from iris.tools.registry import ToolRegistry


def build_registry(
    store: Store,
    archive: ContextArchive | None = None,
    memory: MemoryStore | None = None,
    retriever: Retriever | None = None,
) -> ToolRegistry:
    """A registry with the five tools on the given store.

    With an archive also read_archive; with a memory also remember and update_profile; with
    a retriever also search_docs. Without a memory recall has nothing to find.
    """
    registry = ToolRegistry()
    known = memory if memory is not None else MemoryStore(Database())
    registry.register(recall.SPEC, recall.make(known))
    for module in (search_web, save_note, set_reminder, send_message):
        registry.register(module.SPEC, module.make(store))
    if archive is not None:
        registry.register(read_archive.SPEC, read_archive.make(archive))
    if memory is not None:
        registry.register(remember.SPEC, remember.make(memory))
        registry.register(update_profile.SPEC, update_profile.make(memory))
    if retriever is not None:
        registry.register(search_docs.SPEC, search_docs.make(retriever))
    return registry
