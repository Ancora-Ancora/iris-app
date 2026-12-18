import re

import pytest

from iris.demo_contesto import DETAIL, main


def run(capsys, argv):
    assert main(argv) == 0
    return capsys.readouterr().out


def test_archive_shows_excerpt_header_and_size(capsys):
    out = run(capsys, ["archivio"])
    assert re.search(r"\[archived result arc-1: 400 lines, about \d+ tokens", out)


def test_archive_shows_the_read_and_its_detail(capsys):
    out = run(capsys, ["archivio"])
    assert 'call: read_archive({"ref": "arc-1", "offset": 235, "limit": 5})' in out
    after = out[out.index("call: read_archive") :].splitlines()
    assert after[1].startswith("result: ") and DETAIL in after[1]


def test_archive_shows_the_lines_the_excerpt_announces(capsys):
    lines = run(capsys, ["archivio"]).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("[archived result arc-1"))
    k = int(re.search(r"the first (\d+) lines follow", lines[at]).group(1))
    assert lines[at + 1 : at + 1 + k] == [
        f"line {n}: nothing to report for this entry." for n in range(k)
    ]


def test_archive_detail_is_not_in_the_excerpt(capsys):
    out = run(capsys, ["archivio"])
    header = next(line for line in out.splitlines() if "[archived result arc-1" in line)
    first_read = out.index("call: read_archive")
    assert DETAIL not in out[:first_read]
    assert header


def test_archive_never_prints_the_whole_report(capsys):
    out = run(capsys, ["archivio"])
    assert "line 399" not in out
    assert len(out.splitlines()) < 40


def test_archive_sizes_and_answer(capsys):
    out = run(capsys, ["archivio"])
    assert len(re.findall(r"request \d+: about \d+ tokens", out)) == 3
    assert "stop: completed" in out
    answer = next(line for line in out.splitlines() if line.startswith("answer: "))
    assert DETAIL in answer


def test_budget_stops_before_any_request(capsys):
    out = run(capsys, ["budget"])
    assert "stop: error" in out
    assert re.search(r"context budget of 500 tokens exceeded: about \d+ needed", out)
    assert "requests sent: 0" in out


@pytest.mark.parametrize("argv", [[], ["boh"]])
def test_usage_errors(argv):
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
