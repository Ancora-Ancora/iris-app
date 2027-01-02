import pytest

from iris.schemas.text import invisible, is_blank, text_problem


@pytest.mark.parametrize(
    "char",
    ["\u200b", "\x00", "\x1c", "\r", "\u202e", "\u2066", "\u2028", "\u2029", "\ufeff", "\ud800",
     "\U000e0041"],
)
def test_refused(char):
    assert invisible(f"a{char}b") == f"U+{ord(char):04X}"
    assert invisible(char + "a") == f"U+{ord(char):04X}"


@pytest.mark.parametrize(
    "text",
    ["perché è così", "a\nb\tc", "👨\u200d👩\u200d👧", "می\u200cخواهم", "❤\ufe0f", "a\u00a0b"],
)
def test_accepted(text):
    assert invisible(text) is None and not is_blank(text) and text_problem(text) is None


@pytest.mark.parametrize(
    "text", ["", "  \n\t", "\u200d", "\u200c\u200d", "\u3164", "\u2800", "\ufe0f",
             "\u115f\u1160\uffa0", "\u034f", "\u17b4\u17b5", "\u180b\u180f", "\U00016fe4", "\U0001d159"],
)
def test_blank(text):
    assert is_blank(text) and text_problem(text) == "no visible character"


def test_invisible_is_checked_before_blank():
    assert text_problem("\u202e") == "holds the invisible character U+202E"


@pytest.mark.parametrize("text", ["\u200b", "\ufeff", "\u2060", "\x00", " \u200b\x00 "])
def test_refused_characters_alone_are_blank(text):
    assert is_blank(text)
    assert text_problem(text) == f"holds the invisible character {invisible(text)}"
