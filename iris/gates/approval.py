"""The approval gate: a critical call runs only after a person has seen it and said yes."""

import logging
import sys
import unicodedata
from collections.abc import Callable

try:
    import termios
except ImportError:  # e.g. Windows: no terminal control, so nothing typed early is discarded
    termios = None  # type: ignore[assignment]

from iris.harness.problems import one_line
from iris.schemas.effect import Effect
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


def description(call: ToolCall, effect: Effect) -> str:
    """The question of the terminal on an effect that shows something."""
    shown = effect.shown
    if shown.action == "send_message":
        facts = {key: one_line(value) for key, value in shown.facts}
        lines = [f"send_message to {facts['name']}, {facts['channel']}, {facts['address']}"]
    else:  # no words for it: everything it shows, as it is
        lines = [one_line(call.name)]
        lines += [f"{one_line(key)}: {one_line(value)}" for key, value in shown.facts]
    if shown.text is not None:
        # Every line of the text gets a bar: none can look like a line of the approval gate.
        lines += [f"| {line}" for line in shown.text.split("\n")]
    return "\n".join(lines)


class ApprovalGate:
    def __init__(
        self, registry: ToolRegistry, ask: Callable[[str], bool] = ask_on_terminal
    ) -> None:
        self._registry = registry
        self._ask = ask

    def requires_approval(self, call: ToolCall) -> bool:
        """True for a critical tool, one whose risk is not known, and an effect that shows something."""
        if self._registry.risk(call.name) in (None, RiskLevel.CRITICAL):
            return True
        effect = self._registry.effect(call)
        return effect is not None and effect.shown is not None

    def request(self, call: ToolCall) -> bool:
        """Ask the person about the call's real effect and grant it on a yes; any doubt is a no."""
        try:
            effect = self._registry.effect(call)
            if effect is None or effect.shown is None:
                _log.warning("approval failed, call denied: no effect to show")
                return False
            if self.ask_about(call, effect) is not True:
                return False
            self._registry.grant(call)
            return True
        except KeyboardInterrupt:
            raise
        except BaseException as exc:  # asking runs tool code: it may raise even SystemExit
            _log.warning("approval failed, call denied: %s", type(exc).__name__)
            return False

    def ask_about(self, call: ToolCall, effect: Effect) -> bool:
        """Put the effect to the person; only True is a yes."""
        return self._ask(description(call, effect))
