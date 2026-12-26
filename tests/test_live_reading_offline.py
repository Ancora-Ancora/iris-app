"""The live test of the Reading, run on a scripted model: it must judge the answers, not fail on its own."""

import pytest

from iris.harness.scripted import ScriptedProvider, answer
from tests.live import test_live_reading as live

NOTES = "Da fare\n- Chiamare Marta\n- Comprare il toner\n- Prenotare la sala riunioni"
TABLE = "|  | Gennaio | Febbraio | Marzo |\n|---|---|---|---|\n| Nord | 120 | 135 | 150 |\n| Sud | 80 | 95 | 110 |"


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(live, "has_credentials", lambda *given: True)

    def on(*answers):
        provider = ScriptedProvider([answer(text) for text in answers])
        monkeypatch.setattr(live, "create_provider", lambda settings: provider)
        live.test_a_note_and_a_table("openai", monkeypatch)
        return provider

    return on


def test_right_answers_pass_and_are_counted(run, capsys):
    assert len(run(NOTES, TABLE).requests) == 2
    said = capsys.readouterr().out
    assert "tasks right: 3 of 3" in said and "values right: 6 of 6" in said


@pytest.mark.parametrize("answers", [(NOTES.replace("toner", "tonno"), TABLE), (NOTES, TABLE.replace("95", "96"))])
def test_a_wrong_answer_fails(run, answers):
    with pytest.raises(AssertionError):
        run(*answers)
