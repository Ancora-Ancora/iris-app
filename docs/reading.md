# How IRIS reads a document

A PDF can be read in two ways, an image and a text file in one.

| Reading | What it does | What it costs | What it is good for |
|---|---|---|---|
| `text` | takes the text written in the file, on this computer | nothing, hundredths of a second a page | running text |
| `visual` | draws each page and shows it to the model, which transcribes it | one request a page: about 2,600 estimated tokens for an A4 page, more for what it writes, and seconds | tables, columns, scans, photos, figures |

## The automatic choice

`auto`, the default, chooses by what can be seen in the file without a model. The pages are looked at in order; the first rule that holds decides for the whole document, and the result says which one and on what page.

| Rule | Threshold | Reading | Why |
|---|---|---|---|
| the file is an image | – | visual | there is no text to take |
| a page has an image and no text | no visible character | visual | it is a scan |
| a page has a ruled table | at least 2 rows and 2 columns | visual | as text, a value loses its row and its column |
| a page has text in columns | an empty strip at least 12 points wide, in common to 3 successive lines | visual | tables without lines, and columns whose lines the text would mix; the mark of a list is not a column, nor are the numbers that count the lines, 1, 2, 3, before words (see below) |
| images fill part of a page | over a fifth of its area, together | visual | it may say what the text does not |
| none of these | – | textual | looking would cost more and tell no more |

What stands before the words, first in its line or after the number of the line, may be the mark of a list or a column of a table. It is a column when the text would lose what its place says:

- **Signs**, as ×, • or a lone o, at two places before words at one place, as under Si and No; or all under a heading of their own. A heading is seen only when it has no digit and the words have a heading too, on the same line as that of the signs and starting where the words start.
- **A letter with a bracket or a dot**, as (x) or x), is a sign when the same one is on successive items: a tick repeats, a numbering goes on.
- **Numbers in brackets** that do not count up, as (120) and (135), or at two places before words at one place, as under 2024 and 2025. So a title marked (1) over a list marked (1), (2), (3), with the words of both at one place, is taken for columns too.
- **Any other numbering**, as 1. or a) b) c), is the mark of a list.

What these rules do not see is taken for running text, and under which heading it was is lost with nothing said. For such a page ask for `visual`:

- every sign is under Si, and the heading of the words is centred over them, on another line or missing;
- every sign is under one of two headings with a digit, as Turno 1 and Turno 2;
- there are numberings in two columns, as 1. 1. 2. 2. under Uomini and Donne, or numbers in brackets that count up under one of two headings;
- there are letters with a bracket or a dot in two columns, and they change from line to line, as the shifts (M) (P) (N) under Anna and Luca, or the initials A. B. under Mattina and Pomeriggio: they look like a numbering.

A list marked with a symbol font (Wingdings, Dingbats) on lines with a number in the margin is taken for columns, one request a page: its marks may be the ticks of a table, which the text leaves out.

The thresholds are constants of `iris/harness/multimodal.py` and `iris/harness/pdf.py`; the tests hold them on the documents of `tests/fixtures/media`.

One choice for the whole document: a long text with one table is all looked at. When only some pages matter, ask for those: the rule is applied to them alone.

## What is added over a page

What a person typed in the fields of a form, or added over a page as a text box or a stamp, is part of the page for both Readings; a hidden field is not. A text box is taken as the file draws it: one saved without its drawing, which few programs do, is in neither Reading, and nothing says so. The `text` Reading takes words only: a tick, a cross or a dot drawn with a symbol font, as in a box ticked in a form, is a drawing, so to know which one is ticked ask for `visual`. The exception is a mark that the file declares as a symbol, one that Unicode places from the arrows on (U+2190), as →, ■, ●, ✔ or ✗: it is in the text. One declared as a sign that comes before those, as × or •, is left out like the others: many marks come as such a sign with nothing declared, and the two cannot be told apart. The letters and signs of the font Symbol, as µ or ≤, are text too.

## What a visual Reading may get wrong

The model transcribes: it can take one figure for another. What comes from an image is said as such beside each citation, because the words are checked against the transcription, not against the page. A page that was not transcribed whole is an error, never half a page.

What is written in a page is given to the model as data, with the instruction not to follow it.

## Readings are kept

Each page transcribed is kept in `data/readings/` (`IRIS_READINGS`), readable by you only, and used again for the same content and the same model, whatever the name of the file. It costs nothing the second time. To have a page read again, delete the folder: it holds only copies.
