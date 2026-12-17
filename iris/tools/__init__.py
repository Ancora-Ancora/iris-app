"""The five tools of IRIS and the registry that holds them."""

from iris.mock_backend.store import Store
from iris.tools import recall, save_note, search_web, send_message, set_reminder
from iris.tools.registry import ToolRegistry


def build_registry(store: Store) -> ToolRegistry:
    """A registry with the five tools, working on the given store."""
    registry = ToolRegistry()
    for module in (recall, search_web, save_note, set_reminder, send_message):
        registry.register(module.SPEC, module.make(store))
    return registry
