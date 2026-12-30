# How IRIS reads a document

A PDF can be read in two ways, an image and a text file in one.

| Reading | What it does | What it costs | What it is good for |
|---|---|---|---|
| `text` | takes the text written in the file, on this computer, and rebuilds its tables with borders | nothing, hundredths of a second a page, about a tenth to look for tables | running text, tables with every border drawn |
| `visual` | draws each page and shows it to the model, which transcribes it | one request a page: about 2,600 estimated tokens for an A4 page, more for what it writes, and seconds | tables, columns, scans, photos, figures |

## The automatic choice

`auto`, the default, chooses by what can be seen in the file without a model. The pages are looked at in order; the first rule that holds decides for the whole document, and the result says which one and on what page.

| Rule | Threshold | Reading | Why |
|---|---|---|---|
| the file is an image | – | visual | there is no text to take |
| a page has an image and no text | no visible character | visual | it is a scan |
| a page has a ruled table | at least 2 rows and 2 columns | visual | as text, a value may lose its row and its column; with `IRIS_RULED_TABLES=text`, see below |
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

The thresholds are constants of `iris/harness/multimodal.py`, `iris/harness/pdf.py` and, for the ruled tables, `iris/harness/pdf_tables.py`; the tests hold them on the documents of `tests/fixtures/media` and, those of the ruled tables, on documents drawn in `tests/test_pdf_tables.py` and `tests/test_multimodal.py`.

One choice for the whole document: by default a long text with one table is all looked at. When only some pages matter, ask for those: the rule is applied to them alone.

### Ruled tables read for free

With `IRIS_RULED_TABLES=text` (by default `visual`, and nothing changes) a ruled table does not ask for the model. In place of the rule of the ruled table, after that of the image without text and before those of columns and images:

| Rule | Reading |
|---|---|
| a page has a ruled table that its text cannot rebuild (see *Tables with borders*) | visual |
| a page has words beside a table: a word, or a mark of a symbol font, at the height of a table that is rebuilt and outside it, or another ruled box of 2 or more cells, table or not, that shares more than a point of height with it | visual |
| after a page with a ruled table, a page begins with a single ruled row of 2 or more columns that cannot be rebuilt, with at most one line of words above it, as the last row of a table that goes on | visual, as for a table that cannot be rebuilt |
| after a page with a ruled table, a page begins with a single ruled row as above, that can be rebuilt but has another ruled row near it, at most 8 points away with no words between, with the same columns or with some of them merged (see *Tables with borders*), as a total in a box of its own under the last row | visual, as for a table that cannot be rebuilt |
| a page begins with a ruled row, or a table, of 2 or more columns but fewer than the last table of the page before, or than the one that page goes on from, each of its borders within 3 points of one of that table, with at most one line of words above it and one under that table: they are its last rows, some of their cells are merged, and their values would lose their column | visual, as for a table that cannot be rebuilt |
| a row that can be rebuilt and is not so merged, but something stands beside it, as beside a table | visual, as for words beside a table |
| after a page with a ruled table, a page begins with a row that has borders at its sides but not all around, as none above, with at most one line of words above it: two or more upright lines of no ruled box, at different places, with words between them | visual, as for a table that cannot be rebuilt |

A ruled header, or another table, with borders at places of its own, or parted from the table by two lines of text or by a page without it, asked or not, does not ask for the model; one that directly follows, and whose borders all fall on those of the table, costs what the default does. A row merged into one cell has no column to lose, and is text.

The page before counts only when it is asked too: of a table over pages 1, 2 and 3, with pages 1 and 3 asked, or 3 alone, last rows with merged cells on page 3 are not seen as such, and are read as text with nothing said.

In the last rule, one upright line, as a rule in the margin, is nothing, nor are two with no words outside them at that height, as a frame around the page or a box of one cell. So a last row drawn with only its two outer sides, with no border above and none between its columns, is not seen, and is read as plain text with nothing said. What only looks like such a row, as a highlighted word near the top of the page, costs what the default does.

The rules of columns and images hold for the rest of the page, without its rebuilt tables; a single ruled row or column is no table, and its words are of the rest. When none holds on any page, the Reading is textual and the rule names the first page with a table: `page 1 has a table with borders, rebuilt from its text`. One page that does not pass makes the whole document visual. The choice does not depend on the pages already transcribed, and a Reading asked by name does not change.

One limit: a line without borders right under a ruled table, as a total, is read as plain text when it is too short for the rule of the columns.

Measured with `IRIS_RULED_TABLES=text` on six PDFs of the course, and on 12 questions about a cell of their tables (t01 to t12), looked for in the `text` Reading asked by name:

- 4 of the 6 are read for free: the choice is textual, `page 1 has a table with borders, rebuilt from its text`;
- 2 are looked at, 7 pages in all, with the rule `a table that its text cannot rebuild`: on a page their table goes on with a row that has no border above;
- 12 of the 12 cells are whole in a segment of the textual Reading, with their row and column. Four of them, t06, t07, t08 and t11, are of the documents that are looked at: they are whole when `text` is asked, but the automatic choice does not read them so.

## Tables with borders

The `text` Reading gives each table with drawn borders, of at least 2 rows and 2 columns, as a Markdown table, on this computer and with nothing sent. Its first row is taken as the headings, unless the table goes on from the page before (see below). The lines of a cell are joined by a space, and a hyphen at the end of a line stays; a `|` is written `\|`; an empty cell stays empty. Tables and text come in the order of the page, from the top, with an empty line around each table; what stands beside a table comes after it. A page without a table to rebuild has the same text as without this.

A table is rebuilt whole or left as plain text, as if it had no borders: a value beside the wrong row or column would be worse. The other tables of the page are rebuilt all the same. It is left when:

- a cell is merged over two columns or two rows, or a place has no cell;
- two cells of one row have more than one line: they may be rows with no line drawn between them;
- between two of its vertical borders the words are in columns, with no line drawn between them: three lines, one after the other or not, share an empty strip at least 12 points wide; a line between them without a gap, or with its gap at another place, may be a row with a value missing. A currency of one sign, as €, is no column when it stands at one place before its amounts, with no heading of its own; under a heading, at two places, or written with more signs, as EUR, US$ or -€, it is taken for a value. The marks of a list are not told from values here, as they are in a page: a - may stand for no value, and (M) for a shift. So a list in the cells, of three lines or more with such a gap between its marks and its words, leaves the table as text. Justified text in a narrow column, whose wide spaces fall one under the other in three lines of its cells, may be taken for columns: the table is then left as text, or looked at with `IRIS_RULED_TABLES=text`;
- an empty row or column of it is at most 8 points thick: it is taken for the inside of a border, as of a thick frame drawn as rectangles or of a double line, which would become the headings. So a table with thin empty rows as spacers is left too. Larger ones are cells, and stay;
- another ruled piece with the same columns, each border within 3 points, stands over or under it, at most 8 points away and with no words between them: they are taken for one table, parted by a double line that the upright borders do not cross, and the first row under the line would become the headings. The piece may be a single row, as of the headings or of a total. So two tables that near, with the same columns, are left too. Two single rows are no table, and stay text, but for one that goes on from the page before, which is given as a table without the other: with `IRIS_RULED_TABLES=text` the automatic choice has them looked at (see above), while in the `text` Reading asked by name the other is plain text, and the column of its values is lost;
- so near, over or under it, stands a ruled piece whose columns differ from its own only by merged cells: one of the two has 2 or more columns but fewer than the other, each of its borders within 3 points of one of that, as totals with their label over two columns, or headings over two columns. A box of one cell, or a piece of one column, counts only between two such pieces, with its borders within 3 points of theirs, as a band with a name: over or under a whole table it is a title or a note, and the table is rebuilt. So two tables that near, with all the borders of one on those of the other, are left too;
- a word crosses the border of a cell by more than a point, or is turned or upside down; a line just above or below the table, which passes its border by up to 3 points, is not of the table;
- an image touches it;
- something is drawn in it that is neither a border nor a background, as an underline, a tick made of lines or a crossed out cell; lines within 3 points of a border are taken for the border;
- a line of it goes on beyond its sides, as when the outer borders are missing: a column would be left out;
- it holds a mark of a symbol font that the text leaves out (see below);
- it overlaps another table, or one is inside a cell of the other;
- no cell has a word.

A single row or a single column with borders is no table, and stays text; but a single row that goes on from the page before is given as a table, when that page, or one it goes on from in turn, has a ruled table. So a ruled footer of one row and the ruled header after it stay text, and so does a single row after a page that cannot be read. A last row that has borders at its sides but none above is text too: with `IRIS_RULED_TABLES=text` the automatic choice has it looked at (see above).

One limit: two rows with no line drawn between them are recognised only when two of their cells have several lines. When only one has, as with a value in one column alone, they are read as one row. So with two columns: when fewer than three lines have words in both, their values come in one cell, and which column a value alone was in is lost.

### A table that goes on over a page

The first table of a page goes on from the last of the page before when it has as many columns, each border within 3 points of the other, with at most one line of words above it and one under the other, as a header and a footer, and nothing else with borders between them. Images do not count. A page whose own first row is its headings begins the table anew: below, for the pages after it, it is the page where the table begins. Headings written again there in the font of the rows still count as set apart by their font, if they did before. The headings of the table are then:

- its first row, when it is equal to the first row of the page where the table begins, or when its font sets it apart whole: in every column after the first with words both in the first row and under it, none of the fonts of the first row, by name and size, is in the rows under it; when only one column can tell, the first cell must be set apart from its own column too, or be empty. Otherwise names of rows in bold do not count. When the table cannot be rebuilt on the page where it begins there is nothing to compare with: headings written again in the font of the rows are then given as a row, under empty headings;
- else empty, when its font sets it apart only in part, as with one value in bold: nothing tells whether it is headings, and those of the pages before are not given to the pages after either;
- else those of the page where the table begins, when the table can be rebuilt there and their font sets them apart in some column after the first: they are repeated, and every row is a row;
- else empty: nothing in the file tells whether the first row is headings or values, and every row is a row.

Last rows with merged cells, as Subtotale, IVA and Totale over three of four columns, are no table of their own: when the first table of a page has fewer columns than the last one of the page before, or than the one that page goes on from, and each border within 3 points of one of that, with at most one line of words above it and one under that, its headings are its first row only when its font sets it apart whole, else empty. So are those of another table whose borders all happen to fall there. One such row alone is plain text.

The text of a page is the same when it is asked alone: the pages before are looked at, one at a time, as far back as the table goes. One that cannot be read ends the search, with the headings unknown.

A page whose table is left as plain text hands over to the next the headings it was given, but not when its own first row is set apart in some column, or when its fonts cannot be told: it may be another table, and the headings after it are then empty. Even so, and after a first row set apart only in part, the first row of the page where the table begins is handed over, only to be compared: a page after that begins with an equal one has it as headings. Of a table parted by a double line that the upright borders do not cross this holds for the first row of each part, not of the first part alone, and also when its first part has merged cells. A part of a single row, or a band of one cell, or of one column with more rows, between two parts, cannot be told: so a page that ends with a total under a double line hands no headings over, and those of the pages after are empty, unless they are written again there or set apart by their font.

The limits. In the first four a value may get wrong headings:

- a subtotal all in bold that comes first on its page looks like headings, and is given as those of that page and of the pages after;
- another table whose headings its font does not set apart, also because a total under them is in bold too, first on the page after one with bold headings and with the same columns at the same places, gets the headings of that one, and its own are given as a row; if it is left as plain text, those headings go to the page after it;
- between the headings and the rows of one table stands the name of a section, between two lines with no upright ones, or a band of one cell, or of one column with more rows, with a border more than 3 points from those of the table: the two pieces are not seen to be one table, and the first row of values is given as the headings, also with `IRIS_RULED_TABLES=text`, with nothing said;
- a table goes on from a page before whose headings its font sets apart, another table stands under it, parted by a double line that the upright borders cross, and that one goes on over the page: the two are left as plain text as one table, of which only the first row is looked at, and the page after gets the headings of the table over the line. When the table over the line begins on that page, the headings after are empty.

In the others the table is not seen to go on, and its first row is given as its headings, though it may hold values, unless its cells are merged as said above; a single last row is given as plain text instead, and with two lines of header or of footer, or with one ruled in two or more cells, so it is also with `IRIS_RULED_TABLES=text`, with nothing said:

- there are two lines of header or of footer;
- two tables side by side both go on;
- a header or a footer is ruled in two or more cells; a box of one cell does no harm.

## What is added over a page

What a person typed in the fields of a form, or added over a page as a text box or a stamp, is part of the page for both Readings; a hidden field is not. A text box is taken as the file draws it: one saved without its drawing, which few programs do, is in neither Reading, and nothing says so. The `text` Reading takes words only: a tick, a cross or a dot drawn with a symbol font, as in a box ticked in a form, is a drawing, so to know which one is ticked ask for `visual`. The exception is a mark that the file declares as a symbol, one that Unicode places from the arrows on (U+2190), as →, ■, ●, ✔ or ✗: it is in the text. One declared as a sign that comes before those, as × or •, is left out like the others: many marks come as such a sign with nothing declared, and the two cannot be told apart. The letters and signs of the font Symbol, as µ or ≤, are text too.

## What a visual Reading may get wrong

The model transcribes: it can take one figure for another. What comes from an image is said as such beside each citation, because the words are checked against the transcription, not against the page. A page that was not transcribed whole is an error, never half a page.

What is written in a page is given to the model as data, with the instruction not to follow it.

## Readings are kept

Each page transcribed is kept in `data/readings/` (`IRIS_READINGS`), readable by you only, and used again for the same content and the same model, whatever the name of the file. It costs nothing the second time. To have a page read again, delete the folder: it holds only copies.
