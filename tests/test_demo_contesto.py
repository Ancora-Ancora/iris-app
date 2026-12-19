import re
from pathlib import Path

import pytest

from iris.demo_contesto import DETAIL, HEADER, main
from iris.harness.sample import FACTS, SAMPLE_POLICIES, run_sample

DOCUMENT = Path(__file__).parent.parent / "docs" / "context.md"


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


def test_unknown_scenario_is_a_usage_error():
    with pytest.raises(SystemExit) as stop:
        main(["boh"])
    assert stop.value.code == 2


def table(out):
    rows = [line for line in out.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]


def test_default_compares_the_configurations_in_one_table(capsys):  # Compaction compared
    rows = table(run(capsys, []))
    assert rows[0] == list(HEADER)
    assert [row[0] for row in rows[2:]] == [name for name, _ in SAMPLE_POLICIES]
    off, on, aggressive = (dict(zip(HEADER, row)) for row in rows[2:])
    assert off["compactions"] == "0" and off["summaries"] == "0+0"
    assert int(on["total"]) < int(off["total"]) and int(on["peak"]) < int(off["peak"])
    assert int(on["compactions"]) >= 2 and not on["summaries"].startswith("0+")
    assert int(on["reused"]) > 0
    assert off["facts kept"] == "3 of 3" and aggressive["facts kept"] == "2 of 3"


def test_default_names_the_lost_fact_and_the_archive_holds_it(capsys):  # Compaction compared
    out = run(capsys, [])
    line = out.splitlines()[-1]
    found = re.match(
        r'Configuration "(.+)": first fact lost "(.+)"; no request holds it after exchange (\d+) of 30; '
        r"still in the archive at (arc-\d+(?:, arc-\d+)*)\.$",
        line,
    )
    assert found
    name, fact, last, refs = found.groups()
    result = run_sample(dict(SAMPLE_POLICIES)[name])
    assert fact == next(f for f in FACTS if f not in result.answer)
    assert any(fact in m["content"] for m in result.requests[int(last) - 1])
    assert not any(fact in m["content"] for r in result.requests[int(last) :] for m in r)
    for ref in refs.split(", "):
        assert fact in result.archive.read(ref)


def test_restart_shows_the_handoff_and_the_measures(capsys):  # Restart shown
    out = run(capsys, ["ripartenza"])
    lines = out.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("[restart: the conversation goes on"))
    assert re.search(r"archived whole: arc-\d+; read details with read_archive\]$", lines[first])
    assert "Already done (from the record):" in lines
    assert any(line.startswith("- save_note(") and line.endswith(": done") for line in lines)
    assert "Left to do (the model's estimate, not verified):" in lines
    assert "restarts: 1" in lines
    peak = re.search(r"^peak: (\d+) of (\d+)$", out, re.M)
    assert int(peak.group(1)) <= int(peak.group(2))
    assert lines[-2] == "stop: completed" and lines[-1].startswith("answer: ")


def test_the_document_holds_the_output_of_the_demo(capsys):
    out = run(capsys, [])
    assert out.rstrip("\n") in DOCUMENT.read_text()
