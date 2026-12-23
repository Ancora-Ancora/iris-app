"""The visible-text rule: which characters a domain text may not hold, and what counts as blank."""

import re
import unicodedata

_SURROGATES = re.compile("[\ud800-\udfff]")
_KEPT_CONTROLS = {"\n", "\t"}
_KEPT_FORMATS = {"\u200c", "\u200d"}  # joiners: needed by emoji sequences and Persian
_BLANK_EXTRA = {"\u115f", "\u1160", "\u2800", "\u3164", "\uffa0"}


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


def text_problem(text: str) -> str | None:
    """Why the text is refused, or None. The invisible character is checked first."""
    code = invisible(text)
    if code is not None:
        return f"holds the invisible character {code}"
    if is_blank(text):
        return "no visible character"
    return None
