"""The approval gate: a critical call runs only after a person has seen it and said yes."""

import logging
import sys
import unicodedata
from collections.abc import Callable

try:
    import termios
except ImportError:  # e.g. Windows: no terminal control, so nothing typed early is discarded
    termios = None  # type: ignore[assignment]

from iris.schemas.llm import ToolCall
from iris.schemas.tools import RiskLevel
from iris.tools.registry import ToolRegistry

_YES = frozenset({"y", "yes", "s", "si", "sì"})
_PROMPT = "Approve? [y/N] "
_log = logging.getLogger(__name__)


def _is_yes(line: str) -> bool:
    return unicodedata.normalize("NFC", line).strip().casefold() in _YES


def _is_terminal(stream: object) -> bool:
    try:
        return stream is not None and bool(stream.isatty())  # type: ignore[attr-defined]
    except (ValueError, OSError, AttributeError):
        return False


def _discard_pending_input(stdin: object) -> bool:
    """Drop what was typed before the question: the person has not seen it yet.

    False when the terminal refuses: then early input could answer the question, so deny.
    A stream without a file descriptor has nothing to drop.
    """
    if termios is None:
        return True
    try:
        fd = stdin.fileno()  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError):
        return True
    try:
        termios.tcflush(fd, termios.TCIFLUSH)
    except (termios.error, OSError, ValueError):
        return False
    return True


def ask_on_terminal(description: str) -> bool:
    """Show the description on standard error and read one line; only an explicit yes approves.

    Denies without reading when standard input or standard error is not a terminal, when the
    line is not closed by Enter, and on end of input or an interruption.
    """
    stdin = sys.stdin
    if not (_is_terminal(stdin) and _is_terminal(sys.stderr)):
        try:
            print("approval needs a terminal: the call is denied", file=sys.stderr, flush=True)
        except Exception:
            pass
        return False
    try:
        if not _discard_pending_input(stdin):
            print("typed input could not be discarded: the call is denied", file=sys.stderr)
            return False
        print(description, file=sys.stderr)
        print(_PROMPT, end="", file=sys.stderr, flush=True)
        line = stdin.readline()
    except (KeyboardInterrupt, EOFError, OSError, ValueError):
        return False
    return line.endswith("\n") and _is_yes(line)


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
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # a preview is tool code: it may raise even SystemExit
            _log.warning("approval failed, call denied: %s", type(exc).__name__)
            return False
