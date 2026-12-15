import pytest

from iris.demo_recupero import EXAMPLES, main
from iris.harness.output_parser import parse
from iris.schemas.domain import AgentResponse


def test_default(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "request 1: 2 messages (system, user)" in out
    assert "request 2: 4 messages (system, user, assistant, user)" in out
    first = out.index("request 1:")
    error = out.index("Your previous answer is not valid:")
    assert first < error < out.index("request 2:")
    assert "Done" not in out
    last = out.strip().splitlines()[-1]
    AgentResponse.model_validate_json(last)


def test_examples(capsys):
    assert len(EXAMPLES) == 12
    results = [(label, parse(raw, schema)) for label, raw, schema in EXAMPLES]
    accepted = [label for label, (_, error) in results if error is None]
    assert accepted == ["valid JSON", "JSON in a code block"]
    assert sum(1 for _, (_, error) in results if error is not None) == 10
    assert all("Done" not in raw for _, raw, _ in EXAMPLES)
    assert main(["esempi"]) == 0
    out = capsys.readouterr().out
    for label, _, _ in EXAMPLES:
        assert label in out
    lines = out.splitlines()
    assert sum(1 for line in lines if line.endswith(": accepted")) == 2
    assert sum(1 for line in lines if ": refused: " in line) == 10
    for label, (_, error) in results:
        if error is not None:
            assert f"{label}: refused: {error}" in lines


def test_examples_show_raw_text(capsys):
    assert main(["esempi"]) == 0
    lines = capsys.readouterr().out.splitlines()
    for label, raw, _ in EXAMPLES:
        shown = ["  " + line for line in raw.splitlines()]
        start = next(i for i, line in enumerate(lines) if line.startswith(f"{label}: "))
        assert lines[start + 1 : start + 1 + len(shown)] == shown, label


def test_exhausted(capsys):
    assert main(["esaurito"]) == 0
    out = capsys.readouterr().out
    assert "request 1: 2 messages (system, user)" in out
    assert "request 2: 4 messages (system, user, assistant, user)" in out
    assert "request 3: 6 messages (system, user, assistant, user, assistant, user)" in out
    assert "OutputValidationError" in out
    assert "no valid AgentResponse after 3 attempts (tokens in=" in out


def test_unknown_argument():
    with pytest.raises(SystemExit) as exc:
        main(["altro"])
    assert exc.value.code == 2
