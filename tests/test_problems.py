import pytest

from iris.harness.problems import describe, duplicate_keys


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
