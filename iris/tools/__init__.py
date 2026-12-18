"""The tools of IRIS and the registry that holds them."""

from iris.harness.context_archive import ContextArchive
from iris.mock_backend.store import Store
from iris.tools import read_archive, recall, save_note, search_web, send_message, set_reminder
from iris.tools.registry import ToolRegistry


def build_registry(store: Store, archive: ContextArchive | None = None) -> ToolRegistry:
    """A registry with the five tools on the given store, and read_archive when given an archive."""
    registry = ToolRegistry()
    for module in (recall, search_web, save_note, set_reminder, send_message):
        registry.register(module.SPEC, module.make(store))
    if archive is not None:
        registry.register(read_archive.SPEC, read_archive.make(archive))
    return registry
