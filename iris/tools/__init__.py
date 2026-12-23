"""The tools of IRIS and the registry that holds them."""

from iris.harness.context_archive import ContextArchive
from iris.harness.database import Database
from iris.harness.memory import MemoryStore
from iris.mock_backend.store import Store
from iris.tools import (
    read_archive,
    recall,
    remember,
    save_note,
    search_web,
    send_message,
    set_reminder,
    update_profile,
)
from iris.tools.registry import ToolRegistry


def build_registry(
    store: Store, archive: ContextArchive | None = None, memory: MemoryStore | None = None
) -> ToolRegistry:
    """A registry with the five tools on the given store.

    With an archive also read_archive; with a memory also remember and update_profile. Without one
    recall has nothing to find.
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
    return registry
