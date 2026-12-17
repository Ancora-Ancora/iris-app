"""The approval gate: a critical call runs only after a person has seen it and said yes."""

import sys
import unicodedata
from collections.abc import Callable

from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools.registry import ToolRegistry

_YES = frozenset({"y", "yes", "s", "si", "sì"})
_PROMPT = "Approve? [y/N] "


def _is_yes(line: str) -> bool:
    return unicodedata.normalize("NFC", line).strip().casefold() in _YES


def ask_on_terminal(description: str) -> bool:
    """Show the description on standard error and read one line; only an explicit yes approves."""
    stdin = sys.stdin
    try:
        interactive = stdin is not None and bool(stdin.isatty())
    except (ValueError, OSError):
        interactive = False
    if not interactive:
        print("approval needs a terminal: the call is denied", file=sys.stderr, flush=True)
        return False
    print(description, file=sys.stderr)
    print(_PROMPT, end="", file=sys.stderr, flush=True)
    try:
        line = stdin.readline()
    except (KeyboardInterrupt, EOFError, OSError, ValueError):
        print(file=sys.stderr, flush=True)
        return False
    return _is_yes(line)


def deny_all(description: str) -> bool:
    """The answer of --nega: nothing critical is ever approved."""
    return False


class ApprovalGate:
    def __init__(
        self, registry: ToolRegistry, ask: Callable[[str], bool] = ask_on_terminal
    ) -> None:
        self._registry = registry
        self._ask = ask

    def requires_approval(self, call: ToolCall) -> bool:
        """True for a critical tool and for one whose risk level is not known."""
        return self._registry.risk(call.name) in (None, RiskLevel.CRITICAL)

    def request(self, call: ToolCall) -> bool:
        """Ask the person about the call's real effect; any doubt is a no."""
        try:
            description = self._registry.preview(call)
            return self._ask(description) is True
        except Exception:
            return False
