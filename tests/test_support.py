"""The tables of a text, the extract of a Citation and whether it supports a value."""

from dataclasses import replace
from datetime import date

import pytest

from iris.rag.citations import Checked, Segment, check, contains
from iris.rag.support import CellRef, citation_supports, missing
from iris.rag.tables import Table, cells, tables
from iris.schemas.knowledge import Citation

HEAD = "| Modalità | VB-10 | VB-10 X |\n|---|---|---|"
TABLE = f"{HEAD}\n| Eco | 150 km | 180 km |\n| Tour | 95 km | 115 km |\n| Turbo | 60 km | 75 km |"
CELL = CellRef("scheda.pdf", "Tour", "VB-10 X", "115 km")
NO_VALUE = "the value is missing"
NO_ROW = "the heading of the row is not on the line of the value"
NO_COLUMN = "the heading of the column is missing"


def checked(answer, text):
    [one] = check(answer, {"scheda.pdf#0": {Segment("scheda.pdf", None, text)}})
    return one


def quoting(words, text):
    one = checked(f"«{words}» [scheda.pdf#0]", text)
    assert one.citation is not None
    return one


def cited(quoted, source="scheda.pdf"):
    return Citation(f"{source}#0", source, quoted)


# Citation that supports a value


def test_row_column_and_value_support():
    citation = cited(f"{HEAD}\n| Tour | 95 km | 115 km |")
    assert citation_supports(citation, CELL) and missing(citation, CELL) is None


def test_value_of_another_row_does_not_support():
    quoted = f"{HEAD}\n| Tour | 95 km | 110 km |\n| Turbo | 60 km | 115 km |"
    assert not citation_supports(cited(quoted), CELL)
    assert missing(cited(quoted), CELL) == NO_ROW


def test_value_without_its_row_does_not_support():
    assert missing(cited(f"{HEAD}\n115 km"), CELL) == NO_ROW


def test_value_without_its_column_does_not_support():
    assert missing(cited("| Tour | 95 km | 115 km |"), CELL) == NO_COLUMN


def test_another_document_does_not_support():
    citation = cited(f"{HEAD}\n| Tour | 95 km | 115 km |", "altra.pdf")
    assert missing(citation, CELL) == "it is of another document"
    assert not citation_supports(citation, CELL)


def test_value_that_is_not_there():
    assert missing(cited(f"{HEAD}\n| Tour | 95 km | 110 km |"), CELL) == NO_VALUE
    assert missing(cited(f"{HEAD}\n| Tour | 95 km | 115 |\nkm"), CELL) == NO_VALUE  # not on one line


@pytest.mark.parametrize("written", ["1.150", "150,5", "1150", "-150"])
def test_part_of_a_number_does_not_support(written):
    cell = CellRef("scheda.pdf", "Tour", "VB-10 X", "150")
    assert missing(cited(f"{HEAD}\n| Tour | 95 | {written} |"), cell) == NO_VALUE
    assert citation_supports(cited(f"{HEAD}\n| Tour | 95 | 150 |"), cell)


@pytest.mark.parametrize("sign", [" ", "\u00a0", "\u202f", "'", "\u2019"])
def test_part_of_a_number_with_its_thousands_apart_is_not_there(sign):
    row = f"| Gru | 1{sign}150 € |"
    assert not contains("150 €", row) and not contains("1", row) and not contains("150", f"2{sign}150{sign}300")
    assert contains(f"1{sign}150 €", row)


@pytest.mark.parametrize(
    "text",
    ["| 12 | 150 € |", "nel 2024 150 €", "12\n150 €", "a 12,50 150 €", "da 1.000 150 €", "la VB-10 150 €", "150 € 200", "15, 150 €", "3 150.000 e 150 €"],
)
def test_a_number_beside_another_is_whole(text):
    assert contains("150 €", text)


def test_a_citation_holds_inside_a_number_with_a_space_as_before():
    assert checked("«150 €» [scheda.pdf#0]", "| Gru | 1 150 € |").citation is not None


@pytest.mark.parametrize("row", ["| Tour | 95 | {} |", "|Tour|95|{}|", "|Tour|95|**{}**|"])
@pytest.mark.parametrize("sign", ["-", "+", "\u2212"])
def test_a_sign_beside_a_bar_is_of_the_number(row, sign):
    cell, negative = (CellRef("scheda.pdf", "Tour", "VB-10 X", value) for value in ("150", f"{sign}150"))
    quoted = f"{HEAD}\n{row.format(f'{sign}150')}"
    assert missing(cited(quoted), cell) == NO_VALUE
    assert citation_supports(cited(quoted), negative)


def test_a_citation_holds_beside_a_bar_as_before():
    assert checked("«150» [scheda.pdf#0]", "|Tour|-150|").citation is not None
    assert checked("«150» [scheda.pdf#0]", "| Tour | -150 |").citation is None


def test_emphasis_case_and_spaces_do_not_count():
    head = HEAD.replace("VB-10 X", "**vb-10  x**")
    assert citation_supports(cited(f"{head}\n| **TOUR** | 95 km |  115   km |"), CELL)


def test_contains_regards_whole_words_and_no_case():
    assert contains("tour", "| **TOUR** |") and contains("Città", "CITTÀ")
    assert contains("due parole", "Due\nparole") and contains("domanda", "DO-\nMANDA")
    assert not contains("tour", "| Touring |") and not contains("|", "| a |")


# Extract of a citation


def test_row_quoted_without_headings_gets_them():
    one = checked("«| Turbo | 60 km | 75 km |» [scheda.pdf#0]", TABLE)
    assert one.quoted == "| Turbo | 60 km | 75 km |"
    assert one.extract == f"{HEAD}\n| Turbo | 60 km | 75 km |"
    assert one.headings == ("Modalità", "VB-10", "VB-10 X")
    assert one.citation == cited("| Turbo | 60 km | 75 km |")


def test_rows_quoted_together_stay_on_their_lines():
    one = quoting("| Eco | 150 km | 180 km | | Tour | 95 km | 115 km |", TABLE)
    assert one.extract == f"{HEAD}\n| Eco | 150 km | 180 km |\n| Tour | 95 km | 115 km |"


@pytest.mark.parametrize("begins", ["| Modalità", "VB-10 X"])
def test_headings_quoted_are_not_added(begins):
    words = TABLE[TABLE.index(begins) : TABLE.index("\n| Tour")]
    one = quoting(words, TABLE)
    assert (one.extract, one.headings) == (words, ())


def test_words_from_the_line_of_dashes_get_only_the_line_before():
    one = quoting("|---|---|---|\n| Eco | 150 km | 180 km |", TABLE)
    assert one.extract == f"{HEAD}\n| Eco | 150 km | 180 km |"
    assert one.headings == ("Modalità", "VB-10", "VB-10 X")


def test_only_the_value_quoted_holds_and_does_not_support():
    one = checked("«115 km» [scheda.pdf#0]", TABLE)
    assert one.citation is not None and one.extract == f"{HEAD}\n115 km"
    assert missing(replace(one.citation, quoted=one.extract), CELL) == NO_ROW


def test_headings_lost_by_the_chunking_are_not_added():
    row = "| Tour | 95 km | 115 km |"
    for text in (f"| Eco | 150 km | 180 km |\n{row}", f"|---|---|---|\n{row}"):
        one = quoting(row, text)
        assert (one.extract, one.headings) == (row, ())


@pytest.mark.parametrize("text", [f"Dura a lungo.\n{TABLE}", f"{TABLE}\n\nDura a lungo.", f"{TABLE}\nDura a lungo."])
def test_words_outside_a_table_are_the_extract(text):
    one = quoting("Dura a lungo", text)
    assert (one.extract, one.headings) == ("Dura a lungo", ())


def test_words_that_begin_in_a_sentence_and_reach_a_table():
    one = quoting(f"a lungo: {HEAD}", f"Dura a lungo:\n\n{TABLE}")
    assert (one.extract, one.headings) == (f"a lungo:\n{HEAD}", ())


def test_words_across_two_lines_keep_the_line_end():
    one = quoting("tre giorni a settimana", "Lavoro agile: **tre giorni** a  \r\n  settimana.")
    assert one.quoted == "tre giorni a settimana"
    assert one.extract == "tre giorni a\nsettimana"


@pytest.mark.parametrize(
    "words, extract",
    [
        ("piano socio-economico della zona", "piano socio-economico\ndella zona"),
        ("piano socioeconomico della zona", "piano socioeconomico\ndella zona"),
        ("piano socio- economico della zona", "piano socio-\neconomico\ndella zona"),
        ("economico della zona", "economico\ndella zona"),
    ],
)
def test_word_cut_by_a_hyphen_is_as_it_was_quoted(words, extract):
    assert quoting(words, "Il piano socio-\neconomico\ndella zona.").extract == extract


def test_hyphen_of_the_text_that_was_quoted_stays():
    assert quoting("a - b, -c e d", "a -\nb, -c\ne d").extract == "a -\nb, -c\ne d"


def test_null_character_quoted_at_the_cut_still_holds():
    assert quoting("socio-\0economico della", "socio-\neconomico\ndella").citation


@pytest.mark.parametrize("sign", ["\f", "\u2028"])
def test_only_a_line_end_ends_the_line_of_the_headings(sign):
    one = quoting("| Tour | 95 km |", f"| Mod{sign}alità | VB-10 |\n|---|---|\n| Tour | 95 km |")
    assert one.extract == "| Mod alità | VB-10 |\n|---|---|\n| Tour | 95 km |"


def test_rows_without_outer_bars_stay_apart_after_a_hyphen():
    text = "Modalità | VB-10 X\n---|---\nTour | n-\nTurbo | 115 km"
    one = quoting("Tour | n-\nTurbo | 115 km", text)
    assert one.extract == text
    assert missing(replace(one.citation, quoted=one.extract), CELL) == NO_ROW


def test_lines_that_vanish_or_join_do_not_move_the_headings():
    before = "Il piano socio-\neconomico e la do-\nmanda.\n\n***\n  \n"
    one = quoting("| Tour | 95 km | 115 km |", before + TABLE)
    assert one.extract == f"{HEAD}\n| Tour | 95 km | 115 km |"
    assert quoting("domanda", before + TABLE).extract == "domanda"


def test_each_row_gets_the_headings_of_its_table():
    other = "| Colore | Codice |\n|:--|--:|\n| Rosso | R1 |"
    text = f"{TABLE}\n\nI colori:\n\n{other}\n"
    assert quoting("| Rosso | R1 |", text).extract == other
    assert quoting("| Rosso | R1 |", text).headings == ("Colore", "Codice")
    assert quoting("| Eco | 150 km | 180 km |", text).headings == ("Modalità", "VB-10", "VB-10 X")


def test_words_there_more_than_once_count_where_they_come_first():
    assert quoting("115 km", f"Fino a 115 km.\n\n{TABLE}").extract == "115 km"


def test_headings_are_shown_without_emphasis_and_without_empty_ones():
    text = "|  | **VB-10** | ** ** | «X» |\n|---|---|---|---|\n| Tour | 95 km | 1 | 2 |"
    one = quoting("95 km", text)
    assert one.headings == ("VB-10", "«X»")


@pytest.mark.parametrize("mark", ["- ", "* ", "+ ", "> ", "> - ", "1. ", "2) "])
def test_the_mark_of_a_list_or_a_block_quoted_is_no_heading(mark):
    text = f"{mark}| Voce | Prezzo |\n   |---|---|\n   | Gru | 5 € |"
    assert quoting("| Gru | 5 € |", text).headings == ("Voce", "Prezzo")


@pytest.mark.parametrize(
    "line, headings",
    [("- Voce | Prezzo", ("Voce", "Prezzo")), ("1. Trimestre | 2. Trimestre", ("1. Trimestre", "2. Trimestre")), ("| - | Prezzo |", ("-", "Prezzo"))],
)
def test_only_what_is_before_the_table_is_its_mark(line, headings):
    assert quoting("Gru | 5 €", f"{line}\n---|---\nGru | 5 €").headings == headings


def test_of_two_texts_the_one_that_gives_the_headings_is_cited():
    for n in range(30):  # the order of a set is by chance
        row = f"| Tour | {n} km |"
        alone, whole = (Segment("scheda.pdf", None, text) for text in (row, f"| Modalità | VB-10 |\n|---|---|\n{row}"))
        [one] = check(f"«{row}» [scheda.pdf#0]", {"scheda.pdf#0": {alone, whole}})
        assert one.headings == ("Modalità", "VB-10")


def test_of_two_texts_alike_the_same_is_always_cited():
    days = {check("«Tour» [a.md#0]", {"a.md#0": {Segment("a.md", date(2025, 1, d), f"Tour {n}") for d in (1, 2)}})[0].date for n in range(30)}
    assert days == {date(2025, 1, 2)}


def test_citation_not_verified_has_no_extract():
    assert checked("«| Tour | 999 km |» [scheda.pdf#0]", TABLE) == Checked("| Tour | 999 km |")
    assert (Checked("x").extract, Checked("x").headings) == ("", ())


# Tables


def parts(text):
    return [(text[t.start : t.rows], text[t.rows : t.end]) for t in tables(text)]


def test_table_is_its_headings_and_its_rows():
    text = f"Prima.\n\n{TABLE}\n\nDopo."
    head, rows = f"{HEAD}\n", TABLE.removeprefix(f"{HEAD}\n") + "\n"
    assert parts(text) == [(head, rows)]
    assert tables(text) == [Table(8, 8 + len(head), 8 + len(head) + len(rows))]


def test_table_at_the_end_without_a_line_end():
    assert parts("a | b\n--|--\nc | d") == [("a | b\n--|--\n", "c | d")]


@pytest.mark.parametrize("end", ["", "\n", "\nTesto."])
def test_table_without_rows(end):
    [table] = tables(HEAD + end)
    assert table.start == 0 and table.rows == table.end == len(HEAD) + (end != "")


def test_two_tables():
    text = f"{TABLE}\nTesto.\r\na | b\r\n:-:|---\r\nc | d\r\n"
    assert parts(text)[1:] == [("a | b\r\n:-:|---\r\n", "c | d\r\n")]


@pytest.mark.parametrize("text", ["", "a | b", "a | b\nc | d", "a | b\n| : |\nc | d", "a \\| b\n---\n", "Titolo\n---\na | b"])
def test_lines_that_are_no_table(text):
    assert tables(text) == []


def test_cells_of_a_line():
    assert cells("|  Tour | 95 km ||  |\n") == ("Tour", "95 km")
    assert cells("Tour | 95 km") == ("Tour", "95 km")
    assert cells("| a \\| b | c |") == ("a | b", "c")
