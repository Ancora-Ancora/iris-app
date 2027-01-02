import json
import sys
import unicodedata

import pytest

from iris.harness.problems import describe, duplicate_keys, quoted


def test_up_to_ten_problems():
    assert describe([f"p{i}" for i in range(10)]) == "; ".join(f"p{i}" for i in range(10))


def test_more_than_ten():
    assert describe([f"p{i}" for i in range(11)]).endswith("p9; and 1 more problem")
    assert describe([f"p{i}" for i in range(20000)]).endswith("p9; and 19990 more problems")


def test_long_problem_is_cut():
    assert describe(["x" * 100000]) == "x" * 199 + "…"
    assert describe(["x" * 200]) == "x" * 200


def test_one_line_each():
    assert describe(["a\nb", "c\x1bd"]) == "a b; c d"


def test_duplicate_keys():
    text = '{"a": 1, "a": 2, "b": [{"c": 1, "c": 1}], "a": 3}'
    assert duplicate_keys(text) == ["c", "a"]  # inner objects are decoded first
    assert duplicate_keys('{"a": {"b": 1}, "c": {"b": 1}}') == []


@pytest.mark.parametrize("text", ["", "no", "[" * 100000, '{"a": 1, "a":', '"\ud800"', "9" * 5000])
def test_duplicate_keys_never_raises(text):
    assert duplicate_keys(text) == []


def test_many_distinct_duplicates_stay_linear():
    count = 60000
    text = "{" + ", ".join(f'"k{i}": 1, "k{i}": 2' for i in range(count)) + "}"
    assert duplicate_keys(text) == [f"k{i}" for i in range(count)]


@pytest.mark.parametrize(
    "name",
    ["caffè.md", "Perché no – città, 2ª bozza….md", "tiếng Việt.md", "Łódź.md", "Ελληνικά.md", "Отчёт.md",
     "हिन्दी.md", "日本語.md", "が.md", "한국어.md", "تقرير.md", "foto 😀.png", "a  b.md", 'il "nuovo".md'],
)  # fmt: skip
def test_an_ordinary_name_is_as_it_is(name):
    assert quoted(unicodedata.normalize("NFC", name)) == unicodedata.normalize("NFC", name)


@pytest.mark.parametrize(
    ("name", "read"),
    [
        ("caffe\u0300 e tè.md", r'"caffe\u0300 e tè.md"'),  # only what is written another way
        ("\u212b.md", r'"\u212b.md"'),
        ("\u1112\u1161\u11ab.md", r'"\u1112\u1161\u11ab.md"'),
        ("a\u0301\u0323.md", r'"a\u0301\u0323.md"'),
        ("i\u0307.md", r'"i\u0307.md"'),  # its dot is drawn over that of the letter
        ("❤\ufe0f.md", r'"❤\ufe0f.md"'),
        ("a.md ", '"a.md "'),
        ('"a\\nb.md"', r'"\"a\\nb.md\""'),
    ],
)
def test_what_cannot_be_told_by_eye_is_written_by_its_code(name, read):
    assert quoted(name) == read
    assert json.loads(read) == name


def test_no_two_spellings_of_a_character_read_the_same():
    for char in map(chr, range(sys.maxunicode + 1)):
        spelled = unicodedata.normalize("NFD", char)
        if spelled != char:
            assert quoted(spelled) != quoted(char)
            # Not only different: one of the two is written by codes.
            assert quoted(spelled).startswith('"') or quoted(char).startswith('"')


# The characters Unicode says to draw as nothing (Default_Ignorable_Code_Point), and three blank signs.
NOTHING = [0xAD, 0x34F, 0x61C, 0x115F, 0x1160, 0x17B4, 0x17B5, *range(0x180B, 0x1810), *range(0x200B, 0x2010),
           *range(0x202A, 0x202F), *range(0x2060, 0x2070), 0x3164, *range(0xFE00, 0xFE10), 0xFEFF, 0xFFA0,
           *range(0x1BCA0, 0x1BCA4), *range(0x1D173, 0x1D17B), *range(0xE0000, 0xE0200), 0x2800, 0x16FE4, 0x1D159]  # fmt: skip


def test_a_character_that_shows_nothing_is_never_hidden_in_a_name():
    for char in map(chr, NOTHING):
        read = quoted(f"a{char}.md")
        assert char not in read and json.loads(read) == f"a{char}.md"
