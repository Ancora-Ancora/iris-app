"""In-memory archive of texts too large for the context, with bounded reads."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from iris.harness.tokens import bytes_to_tokens, estimate

MAX_LINE = 200
_KINDS = ("tool_result", "compacted")


@dataclass(frozen=True)
class _Entry:
    lines: list[str]
    tokens: int
    split: bool


def split_lines(text: str) -> tuple[list[str], bool]:
    """The lines of a text, none longer than MAX_LINE, and whether any line was split."""
    lines: list[str] = []
    split = False
    for line in text.split("\n"):
        if len(line) <= MAX_LINE:
            lines.append(line)
        else:
            split = True
            lines.extend(line[i : i + MAX_LINE] for i in range(0, len(line), MAX_LINE))
    return lines, split


class ContextArchive:
    def __init__(self, max_read_tokens: int = 2_000) -> None:
        self._max_read_tokens = max_read_tokens
        self._entries: dict[str, _Entry] = {}

    @classmethod
    def restored(
        cls, entries: Iterable[tuple[str, str, int, bool]], max_read_tokens: int = 2_000
    ) -> ContextArchive:
        """An Archive with what `entries` gave of another; new references go on from there."""
        archive = cls(max_read_tokens)
        archive._entries = {
            ref: _Entry(content.split("\n"), tokens, bool(split)) for ref, content, tokens, split in entries
        }
        return archive

    def entries(self) -> list[tuple[str, str, int, bool]]:
        """Each reference with its text, as cut in lines, its tokens and whether a line was cut."""
        return [(ref, "\n".join(e.lines), e.tokens, e.split) for ref, e in list(self._entries.items())]

    @property
    def max_read_tokens(self) -> int:
        return self._max_read_tokens

    def save(self, content: str, kind: str) -> str:
        if kind not in _KINDS:
            raise ValueError(f"unknown archive kind {kind!r}")
        lines, split = split_lines(content)
        ref = f"arc-{len(self._entries) + 1}"
        self._entries[ref] = _Entry(lines, estimate(content), split)
        return ref

    def size(self, ref: str) -> tuple[int, int, bool]:
        entry = self._entries[ref]
        return len(entry.lines), entry.tokens, entry.split

    def read(self, ref: str, offset: int = 0, limit: int = 200) -> str:
        entry = self._entries[ref]
        total = len(entry.lines)
        if offset < 0 or limit < 1:
            raise ValueError("offset must be at least 0 and limit at least 1")
        if offset >= total:
            raise ValueError(f"offset {offset} is past the end: the text has {total} lines")
        portion = entry.lines[offset : offset + limit]
        text = "\n".join(portion)
        if estimate(text) <= self._max_read_tokens:
            return text
        size = 0
        kept = 0
        for line in portion:
            added = len(line.encode("utf-8", errors="surrogatepass")) + (1 if kept else 0)
            note = self._note(offset, offset + kept, total)
            # +1 for the newline before the note
            if kept and bytes_to_tokens(size + added + 1 + len(note.encode("utf-8"))) > self._max_read_tokens:
                break
            size += added
            kept += 1
        last = offset + kept - 1
        return "\n".join(portion[:kept]) + "\n" + self._note(offset, last, total)

    @staticmethod
    def _note(a: int, b: int, n: int) -> str:
        return f"[cut: lines {a}-{b} of {n}, counting from 0; read on with offset={b + 1}]"
