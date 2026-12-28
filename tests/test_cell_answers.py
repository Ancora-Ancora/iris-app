"""The questions on cells of tables, and what an answer to one of them counts."""

import json
from datetime import datetime, timezone

import pytest

from iris.rag.cell_answers import CompareError, Question, judged, read_questions, right
from iris.rag.citations import Segment
from iris.rag.support import CellRef
from iris.schemas.llm import ToolCall, Usage
from iris.schemas.run import AgentRun, StopReason, Turn
from iris.schemas.tools import ToolResult
from tests.draw_chunking import CORPUS

QUESTIONS = CORPUS / "domande.jsonl"
LINE = {
    "id": "q01",
    "question": "Quanta autonomia ha la VB-10 X in modalità Tour?",
    "answer": "115 km",
    "cell": {"source_ref": "scheda.pdf", "row": "Tour", "column": "VB-10 X", "value": "115 km"},
    "accept": [["115 km"], ["115.000 metri"]],
}
TOUR = Question("q01", LINE["question"], CellRef("scheda.pdf", "Tour", "VB-10 X", "115 km"), (("115 km",), ("115.000 metri",)))
ROW = "| Tour | 95 km | 115 km |"
SHEET = f"| Modalità | VB-10 | VB-10 X |\n|---|---|---|\n| Eco | 130 km | 160 km |\n{ROW}"


def lines(*items):
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"


# Questions


def test_our_questions_are_read():
    found = read_questions(QUESTIONS)
    assert [q.id for q in found] == [f"n{n:02d}" for n in range(1, 13)]
    assert found[1].cell == CellRef("listino-noleggio.pdf", "Generatore 3 kW", "Peso", "42 kg")
    assert found[1].accept == (("42 kg",), ("42 chili",), ("42 chilogrammi",))
    priced = [q for q in found if q.cell.value.endswith(" €")]
    assert len(priced) == 6 and all(right(f"Sono € {q.cell.value[:-2]},00.", q.accept) for q in priced)


def test_questions_in_the_shape_of_the_course(tmp_path):
    (tmp_path / "q.jsonl").write_text(lines(LINE), encoding="utf-8")
    assert read_questions(tmp_path / "q.jsonl") == [TOUR]


@pytest.mark.parametrize(
    "third, told",
    [
        (json.dumps({k: v for k, v in LINE.items() if k != "cell"}), "cell"),
        ("{", "JSON"),
        (json.dumps(LINE | {"id": "q03", "accept": [[]]}), "accept"),
        (json.dumps(LINE | {"id": "q03", "accept": []}), "accept"),
        (json.dumps(LINE), "q01"),
    ],
)
def test_a_line_that_is_not_a_question(tmp_path, third, told):
    (tmp_path / "q.jsonl").write_text(lines(LINE, LINE | {"id": "q02"}) + third + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="line 3") as error:
        read_questions(tmp_path / "q.jsonl")
    assert told in str(error.value)


def test_a_file_without_questions(tmp_path):
    (tmp_path / "q.jsonl").write_text("\n")
    for path in (tmp_path / "q.jsonl", tmp_path / "none.jsonl"):
        with pytest.raises(CompareError, match=path.name):
            read_questions(path)


# The value given in an answer


@pytest.mark.parametrize("said, expected", [("Il martello.", False), ("Martello e incudine.", True), ("La pinza", True)])
def test_alternatives(said, expected):
    assert right(said, (("martello", "incudine"), ("pinza",))) is expected


@pytest.mark.parametrize(
    "said, expected",
    [
        ("L'autonomia è di 115 km.", True),
        ("L'autonomia è di «115 km» [scheda.pdf#0]", True),
        ("Sono 95 km: «| Tour | 95 km | 115 km |» [scheda.pdf#0]", False),
        ("Sono 95 km: “| Tour | 95 km | 115 km |” [scheda.pdf#0]", False),
        ('Sono 95 km: "| Tour | 95 km | 115 km |" [scheda.pdf#0]', False),
        ("Sono 95 km: «| Tour «X» | 95 km | 115 km |» [scheda.pdf#0]", False),
        (f"Sono 95 km: «{SHEET}» [scheda.pdf#0]", False),
        ("«| Tour | 95 km | 115 km |» [scheda.pdf#0]", False),
        ("Sono 115 km: «| Tour | 95 km | 115 km |» [scheda.pdf#0]\n\n[GOAL_COMPLETE]", True),
        ("Sono 1.115 km.", False),
        ("", False),
    ],
)
def test_a_row_quoted_is_not_the_value_given(said, expected):
    assert right(said, TOUR.accept) is expected


@pytest.mark.parametrize(
    "said, wanted, expected",
    [
        ("Sono 150€.", "150 €", True),
        ("Sono **150**€.", "150 €", True),
        ("Sono 150\u00a0€.", "150€", True),
        ("Pesa 42kg", "42 kg", True),
        ("Pesa 42 kg", "42kg", True),
        ("Costa €150", "€ 150", True),
        ("È larga 76cm", "76 cm", True),
        ("Il 64 % di tutto", "64%", True),
        ("Sono 1.150€", "150 €", False),
        ("Sono 150,50€", "150 €", False),
        ("Assorbe 150 kWh", "150 kW", False),
        ("Assorbe 150kWh", "150 kW", False),
        ("Nel 1987 e poi", "1987", True),
    ],
)
def test_the_space_before_a_unit_does_not_count(said, wanted, expected):
    assert right(said, ((wanted,),)) is expected


# What an answer counts


def run_that(said, stop=StopReason.COMPLETED, **more):
    segments = [
        {"id": "scheda.pdf#0", "source": "scheda.pdf", "date": "data non indicata", "text": SHEET},
        {"id": "altra.pdf#0", "source": "altra.pdf", "date": "data non indicata", "text": SHEET},
    ]
    now = datetime.now(timezone.utc)
    turn = Turn(1, [ToolCall("1", "search_docs", "{}")], [ToolResult("1", json.dumps({"segments": segments}), None)], None)
    return AgentRun("r", [turn], said, stop, Usage(0, 0), now, now, **more)


def counted(said, **more):
    one = judged(TOUR, run_that(said, **more))
    return one.right, one.supporting, one.not_supporting, one.unverified


def test_right_value_with_the_wrong_proof():  # AC13
    said = "Sono 115 km: «| Eco | 130 km | 160 km |» [scheda.pdf#0]"
    assert counted(said) == (True, 0, 1, 0)
    assert not judged(TOUR, run_that(said)).right_and_supported


def test_each_citation_is_counted_once_in_its_place():
    row = "«| Tour | 95 km | 115 km |»"
    said = f"115 km: {row} [scheda.pdf#0], «115 km» [scheda.pdf#0], {row} [altra.pdf#0], «| Tour | 9 km |» [scheda.pdf#0]. [GOAL_COMPLETE]"
    assert counted(said) == (True, 1, 1, 2)
    assert judged(TOUR, run_that(said)).right_and_supported


def test_a_wrong_value_with_the_right_proof():
    said = "Sono 95 km: «| Tour | 95 km | 115 km |» [scheda.pdf#0]"
    assert counted(said) == (False, 1, 0, 0) and not judged(TOUR, run_that(said)).right_and_supported


def test_an_answer_without_citations():
    assert counted("115 km.") == (True, 0, 0, 0)


def test_a_run_that_stopped_counts_nothing():
    said = "I stopped. 115 km «| Tour | 95 km | 115 km |» [scheda.pdf#0]"
    assert counted(said, stop=StopReason.ERROR, stop_detail="down") == (False, 0, 0, 0)
    assert "down" in judged(TOUR, run_that(said, stop=StopReason.ERROR, stop_detail="down")).failed


@pytest.mark.parametrize("stop", [StopReason.MAX_TURNS, StopReason.MAX_TIME, StopReason.MAX_COST, StopReason.DENIED])
def test_a_run_stopped_by_iris_is_no_failure(stop):
    one = judged(TOUR, run_that("I stopped. 115 km", stop=stop, stop_detail="a limit"))
    assert (one.right, one.failed) == (False, None) and "a limit" in one.stopped


CITED = f"«{ROW}» [scheda.pdf#0]"


@pytest.mark.parametrize(
    "copied",
    [
        f"> {ROW}",
        SHEET,
        f"```\n{ROW}\n```",
        f"> > {ROW}",
        "Tour | 95 km | 115 km",
        "|Tour|**95 km**|  115   km |",
        f"La riga: {ROW}",
        f"- {ROW}",
        f'"{SHEET}" [scheda.pdf#0]',
        "> Tour | 95 km | 115 km [scheda.pdf#0]",
        "Tour | 95 km | 115 km (fonte: scheda.pdf, pagina 1).",
        "Tour | 95 km | 115 km — scheda.pdf#0",
        "1. Tour | 95 km | 115 km",
        "2) **Tour** | 95 km | 115 km",
        "- 1. Tour | 95 km | 115 km",
        "(Tour | 95 km | 115 km)",
        "1. (Tour | 95 km | 115 km).",
        "(Tour | 95 km | 115 km) [scheda.pdf#0]",
        "(Tour | 95 km | 115 km, scheda.pdf#0)",
    ],
)
def test_a_row_copied_without_quotation_marks_is_not_the_value_given(copied):
    assert counted(f"**95 km**\n\n{copied}\n\n{CITED}")[0] is False
    assert counted(f"**115 km**\n\n{copied}\n\n{CITED}")[:2] == (True, 1)


@pytest.mark.parametrize("own", ["| Tour | 115 km |", "Tour | 115 km", "1. Tour | 115 km", "(Tour | 115 km)", "| Autonomia |\n|---|\n| 115 km |"])
def test_a_table_of_the_model_gives_the_value(own):
    assert counted(f"{own}\n\n{CITED}") == (True, 1, 0, 0)


@pytest.mark.parametrize(
    "row, copied",
    [
        ("1. Gru | 5 € | 9 €", "1. Gru | 5 € | 9 €"),
        ("1. Gru | 5 € | 9 €", "- 1. Gru | 5 € | 9 €"),
        ("1. Gru | 5 € | 9 €", "2) **1. Gru** | 5 € | 9 € [listino.pdf#0]"),
        ("1. Gru | 5 € | 9 €", "(1. Gru | 5 € | 9 €)"),
        ("- Gru | 5 € | 9 €", "> - Gru | 5 € | 9 €"),
        ("> 100 kg | 5 € | 9 €", "> 100 kg | 5 € | 9 €"),
        ("(a) Gru | 5 € | 9 € (IVA)", "(a) Gru | 5 € | 9 € (IVA)"),
        ("(a) Gru | 5 € | 9 € (IVA)", "1. (a) Gru | 5 € | 9 € (IVA)"),
        ("(a) Gru | 5 € | 9 € (IVA)", "((a) Gru | 5 € | 9 € (IVA))"),
    ],
)
def test_a_row_copied_keeps_the_number_and_the_brackets_of_its_own_cells(row, copied):
    found = {"listino.pdf#0": {Segment("listino.pdf", None, f"| Voce | Oggi | Domani |\n|---|---|---|\n| {row} |")}}
    assert not right(f"5 €\n\n{copied}", [["9 €"]], found)
    assert right(f"9 €\n\n{copied}", [["9 €"]], found)


def test_a_piece_of_a_row_found_takes_nothing_off_a_table_of_the_model():
    found = {"scheda.pdf#0": {Segment("scheda.pdf", None, "115 km |\n| Turbo | 60 km | 75 km |")}}
    assert right("Tour | 115 km", TOUR.accept, found) and right("| Tour | 115 km |", TOUR.accept, found)


@pytest.mark.parametrize(
    "named",
    [
        "[riunione-1987-11-28.pdf#p1]",
        "(riunione-1987-11-28.pdf#1)",
        "【riunione-1987-11-28.pdf#1】",
        "riunione-1987-11-28.pdf#p1",
        "`riunione-1987-11-28.pdf#p1`",
        "[riunione-1987-11-28.pdf]",
        "[fonte: riunione-1987-11-28.pdf, pagina 2]",
        "[altra.pdf#1, riunione-1987-11-28.pdf#2]",
        "[altra.pdf#3, 1987]",
        "[altra.pdf, pagine 3 e 1987]",
        "[altra.pdf, pagina 3, 1987-11-28]",
        "[Riunione del 1987 finale.pdf#1]",
        "[atti, anno 1987.pdf#p2]",
        "atti, anno 1987.pdf",
    ],
)
def test_what_names_a_source_is_not_the_value(named):
    found = {"atti, anno 1987.pdf#p2": {Segment("atti, anno 1987.pdf", None, "x")}}
    assert not right(f"Fu nel 1990: «si decise» {named}.", (("1987",),), found)
    assert right(f"Fu nel 1987: «si decise» {named}.", (("1987",),), found)


@pytest.mark.parametrize("said", ["(115 km, scheda.pdf#0)", "[scheda.pdf#0], 115 km", "scheda.pdf#0, 115 km", "scheda.pdf, 115 km"])
def test_the_value_beside_the_name_of_a_source_counts(said):
    assert right(said, TOUR.accept)


@pytest.mark.parametrize(
    "said",
    ["Autonomia Tour (115 km — scheda.pdf#0)", "(115 km secondo scheda.pdf#0)", "[115 km, da Scheda.pdf, pagina 2]", "(115 km scheda.pdf)"],
)
def test_the_words_before_the_name_of_a_source_found_count(said):
    found = {"scheda.pdf#0": {Segment("scheda.pdf", None, SHEET)}}
    assert right(said, TOUR.accept, found)


def test_the_end_of_another_name_is_not_a_source_found():
    found = {"scheda.pdf#0": {Segment("scheda.pdf", None, SHEET)}}
    for name in ("riunione-1987-scheda.pdf#1", "atti/1987/scheda.pdf#1"):
        assert not right(f"Fu nel 1990 [{name}] ({name})", (("1987",),), found)


def test_a_negative_number_in_a_table_of_the_model_is_another_value():
    assert not right("|Saldo|-150|", (("150",),)) and right("|Saldo|-150|", (("-150",),))
