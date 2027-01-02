"""The visible-text rule: which characters a domain text may not hold, what counts as blank, and what no eye can tell."""

import json
import re
import unicodedata
from collections.abc import Iterator

_SURROGATES = re.compile("[\ud800-\udfff]")
_KEPT_CONTROLS = {"\n", "\t"}
_KEPT_FORMATS = {"\u200c", "\u200d"}  # joiners: needed by emoji sequences and Persian
_BLANK_EXTRA = {
    "\u034f", "\u115f", "\u1160", "\u17b4", "\u17b5", "\u180b", "\u180c", "\u180d", "\u180f", "\u2800",
    "\u3164", "\uffa0", "\U00016fe4", "\U0001d159",
}  # fmt: skip
_DOT_ABOVE = "\u0307"
_DOTTED = "iıjȷ"  # with the mark above, the same dot as the letter's own


def _refused(char: str) -> bool:
    category = unicodedata.category(char)
    if category == "Cc":
        return char not in _KEPT_CONTROLS
    if category == "Cf":
        return char not in _KEPT_FORMATS
    return category in {"Cs", "Zl", "Zp"}


def _is_selector(char: str) -> bool:
    return "\ufe00" <= char <= "\ufe0f" or "\U000e0100" <= char <= "\U000e01ef"


def invisible(text: str) -> str | None:
    """Code (e.g. "U+202E") of the first refused character, or None."""
    for char in text:
        if _refused(char):
            return f"U+{ord(char):04X}"
    return None


def visible_only(text: str) -> str:
    """The text with every refused character replaced by a space; line feed and tab stay."""
    return "".join(" " if _refused(char) else char for char in text)


def writable(text: str) -> str:
    """The text with every lone surrogate, which no file can hold, replaced by U+FFFD."""
    return _SURROGATES.sub("\ufffd", text)


def is_blank(text: str) -> bool:
    """True if nothing in the text can be seen; refused characters are not seen either."""
    return all(
        char.isspace() or _refused(char) or char in _KEPT_FORMATS or char in _BLANK_EXTRA or _is_selector(char)
        for char in text
    )


def spelled_out(text: str, *, keep: str = "") -> str:
    """The text with what no eye can tell written by its code, as JSON writes it; `keep` stays.

    That is what shows nothing, and the characters that can also be written in another way that is drawn
    the same: `è` stays, a plain `e` with the accent after it does not. Alike letters of two alphabets do.
    """
    if text.isascii() and text.isprintable():
        return text
    written: list[str] = []
    for drawn in _drawn_together(text):
        another_way = _is_written_another_way(drawn)
        for char in drawn:
            hidden = _shows_nothing(char) or (another_way and char > "\x7f")
            written.append(json.dumps(char)[1:-1] if hidden and char not in keep else char)
    return "".join(written)


def _shows_nothing(char: str) -> bool:
    """A space shows; any other kind of blank reads as one."""
    return not char.isprintable() or char in _BLANK_EXTRA or _is_selector(char)


def _is_written_another_way(drawn: str) -> bool:
    return not unicodedata.is_normalized("NFC", drawn) or (drawn[0] in _DOTTED and _DOT_ABOVE in drawn)


def _drawn_together(text: str) -> Iterator[str]:
    """Each character with the marks after it, and with the pieces it is one syllable with, as in Korean."""
    drawn = ""
    for char in text:
        if drawn and not (unicodedata.category(char).startswith("M") or _composes(drawn, char)):
            yield drawn
            drawn = ""
        drawn += char
    if drawn:
        yield drawn


def _composes(drawn: str, char: str) -> bool:
    if char <= "\x7f":
        return False
    whole = unicodedata.normalize("NFC", drawn + char)
    return whole != unicodedata.normalize("NFC", drawn) + unicodedata.normalize("NFC", char)


def text_problem(text: str) -> str | None:
    """Why the text is refused, or None. The invisible character is checked first."""
    code = invisible(text)
    if code is not None:
        return f"holds the invisible character {code}"
    if is_blank(text):
        return "no visible character"
    return None
