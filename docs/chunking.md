# How the documents are cut

IRIS answers from passages of the documents, not from whole documents: each page is cut into passages (Segments), and a search gives the model at most five of them. A table longer than a passage is cut too, and a row far from its headings no longer says what its values are.

**The question:** which way of cutting gives the most right answers, with a citation that proves them, when what is asked is one cell of a table?

The question, the method and the rule below were written before the live comparison, which costs money and is run once on each corpus. The results go in the last section, whatever they are.

## What is compared

Four chunkings. The size and the overlap are in characters.

| Chunking | How it cuts |
|---|---|
| `fixed` 800/100 | at the size, wherever that falls |
| `recursive` 800/100 | at the end of a paragraph, a line or a sentence when it can; **the one in use** |
| `table` 800/100 | as `recursive`, but a table is cut between rows, and its headings are repeated in each passage that goes on with it |
| `table` 1200/100 | the same, with longer passages |

Two corpora, twelve questions each, every question on one cell:

- **ours**, in `evals/chunking/`: 3 PDFs, 5 pages;
- **the course's**: 6 PDFs, 18 pages. It is not in this repository: only the identifiers of its questions and the numbers are written here.

Every question is asked once with each chunking: 2 × 12 × 4 = 96 Runs. Each chunking has a new index and each question a new conversation. Model, embeddings, number of passages and threshold are those of IRIS. The Tools that read a whole document or search the web are not offered, since they would go round the passages. The command is `python -m iris.rag.compare_chunking ... --live`, once for each corpus.

## What each number means

The first four are those the course asks for; the others tell where a value was lost.

| Number | What it counts |
|---|---|
| answers with the expected value | answers that say the value themselves |
| citations that support it | citations of the right document with the value and the heading of its row on one line, and the heading of its column. Headings that the program adds to the words quoted count |
| citations of the right document that do not | those whose words are there, but do not prove the value |
| segments indexed | the passages made from the corpus |
| **answers right and supported** | answers with the expected value and at least one citation that supports it |
| citations not verified or of another document | the words are not in the passage named, or the document is not the right one |
| cells whole in a segment | cells with value, row and column together in some passage, found or not |
| **cells found** | cells whole in one of the passages that a search with the question, as it is written, gives. The program makes this search, not the model |
| runs with a result over the size | Runs where a search result was too long to be shown whole |
| **tokens** | those of the Runs. The pages read by the model are counted apart: they are read once, for all the chunkings |

The rule uses the three in bold.

Three things are counted in the same way for every chunking:

- **A row copied is not an answer.** A value given only by copying a row of the table, even one of two columns, does not count as given: the row may hold other values, and the answer has not said which one it means.
- **A result over the size of IRIS** (`IRIS_MAX_TOOL_RESULT_TOKENS`) goes to the Archive, and the model sees only a part of it unless it reads the rest. It is expected more often with `table` 1200/100, whose passages are longer. It is part of how IRIS works, so it is counted and not removed.
- **A Run stopped by a limit of IRIS** is an answer missing: it counts as not right.

A request that the service failed is asked again at most twice. If it still fails, the comparison is not complete.

## The rule

It is applied to the sums of the two corpora.

1. The best is the chunking with most **answers right and supported**. Those within one answer of it are equal to it and stay; the others are out.
2. Among those that stay, the one with most **cells found**.
3. If they are still equal, the one with fewest **tokens**.
4. If they are still equal, the one in use, `recursive` 800/100; when it is not among them, the first of them in the order in which the command prints them, `fixed` 800/100, `recursive` 800/100, `table` 800/100, `table` 1200/100.

The rule uses the numbers the command counts: an answer read by eye that the command judged wrongly is told beside them and does not change the choice, even when it would have.

The rule needs both corpora complete: if one is not, nothing is chosen, only that one may be run again, if the user agrees, and the numbers of the complete one stay as they are. No complete comparison is ever run again: the result stands whatever it is.

If the live comparison is not made, `recursive` 800/100 stays, and this document says that it was not measured live. A comparison with the simulated model decides nothing.

An example, with invented numbers:

| | right and supported | cells found |
|---|---|---|
| first | 18 | 15 |
| second | 17 | 19 |

The best has 18, and 17 is within one of it, so both stay. The second has more cells found, 19 against 15: **the second is chosen**, and the tokens are not looked at.

## Limits known before the numbers

- **Each question is asked once.** Another Run could answer differently: this is why a difference of one answer decides nothing.
- **Two of our cells can be whole in no passage.** The third page of the price list goes on with the table without its headings, and pages are cut one at a time, so no chunking can give them back. On our corpus the cells whole, the cells found and the answers right and supported can be ten at most, for every chunking.
- **The heading of the column is looked for anywhere in the words quoted.** A whole row quoted with all its headings supports each of its values; the answer must say the right one by itself.
- **The model may not quote the whole row.** Such citations are among those that do not support.
- **The program can misjudge two kinds of answer**: a whole table copied on one line, which it does not recognise as rows copied, and a value written right after a page, as in `(x.pdf, pagina 2, 5 h)`, which it takes for another page. Such answers are read by eye in the file of the Runs.
- **Only cells of tables are asked**, on two small corpora: the numbers say nothing of running text.

## Results

Measured live on 2026-12-28, once on each corpus, at commit 4a8762e, with `gpt-6-luna` and the embeddings `text-embedding-3-small`. Both comparisons are complete, and no request had to be asked again. **The choice is `table` 1200/100**, by a margin of one cell found. It is the chunking in use from now on: where the text above says `recursive` 800/100, it speaks of the time before the numbers.

### The numbers

Our corpus:

| | `fixed` 800/100 | `recursive` 800/100 | `table` 800/100 | `table` 1200/100 |
|---|---|---|---|---|
| answers with the expected value | 7 | 8 | 9 | 8 |
| citations that support it | 4 | 4 | 6 | 6 |
| citations of the right document that do not | 3 | 3 | 2 | 1 |
| segments indexed | 10 | 11 | 11 | 9 |
| **answers right and supported** | 4 | 4 | 6 | 6 |
| citations not verified or of another document | 0 | 1 | 2 | 0 |
| cells whole in a segment | 8 | 8 | 10 | 10 |
| **cells found** | 8 | 8 | 10 | 10 |
| runs with a result over the size | 0 | 0 | 0 | 0 |
| **tokens** | 56,720 | 50,279 | 69,073 | 50,756 |

The course's corpus:

| | `fixed` 800/100 | `recursive` 800/100 | `table` 800/100 | `table` 1200/100 |
|---|---|---|---|---|
| answers with the expected value | 12 | 12 | 12 | 11 |
| citations that support it | 9 | 9 | 10 | 9 |
| citations of the right document that do not | 2 | 2 | 1 | 2 |
| segments indexed | 53 | 60 | 60 | 40 |
| **answers right and supported** | 9 | 9 | 10 | 9 |
| citations not verified or of another document | 1 | 1 | 2 | 2 |
| cells whole in a segment | 11 | 11 | 12 | 12 |
| **cells found** | 10 | 9 | 10 | 11 |
| runs with a result over the size | 0 | 0 | 0 | 7 |
| **tokens** | 65,112 | 59,170 | 58,847 | 84,348 |

The two together, 24 questions:

| | `fixed` 800/100 | `recursive` 800/100 | `table` 800/100 | `table` 1200/100 |
|---|---|---|---|---|
| answers with the expected value | 19 | 20 | 21 | 19 |
| citations that support it | 13 | 13 | 16 | 15 |
| citations of the right document that do not | 5 | 5 | 3 | 3 |
| segments indexed | 63 | 71 | 71 | 49 |
| **answers right and supported** | 13 | 13 | 16 | 15 |
| citations not verified or of another document | 1 | 2 | 4 | 2 |
| cells whole in a segment | 19 | 19 | 22 | 22 |
| **cells found** | 18 | 17 | 20 | 21 |
| runs with a result over the size | 0 | 0 | 0 | 7 |
| **tokens** | 121,832 | 109,449 | 127,920 | 135,104 |

Reading the pages took 17,413 tokens for our corpus and 64,669 for the course's, once for all the chunkings.

### The rule, step by step

1. The most answers right and supported are 16, of `table` 800/100. `table` 1200/100 has 15, within one, and stays. The other two have 13 and are out.
2. Of the two that stay, `table` 1200/100 has 21 cells found and `table` 800/100 has 20: **`table` 1200/100 is chosen**.
3. The tokens are not looked at.

### How solid it is

- **What is solid is what the program counts without the model**: with both `table` chunkings more cells are whole in a passage (22 and 22, against 19 and 19) and more are found by the search (20 and 21, against 18 and 17).
- **The lead in answers right and supported is weaker** (16 and 15, against 13 and 13): part of it comes from questions where the cut made no difference. In n10 and n11 all four chunkings had the cell whole and found, but `fixed` and `recursive` 800/100 have no answer that counts: in n10 one made no search and the other quoted nothing, in n11 the right row was quoted in a form the program does not count. Without these two questions the numbers are 13, 13, 14 and 13, in the order of the tables: `table` 800/100 is one answer ahead, `table` 1200/100 none.
- **The same noise also goes against `table`**, as in n09 and t04. On the 16 questions whose cell all four chunkings found, the answers right and supported are 11, 12, 13 and 12; on the other 8, where the cut or the search made a difference, they are 2, 1, 3 and 3. These are differences of one or two answers, with one Run for each question: they agree with the cells, but prove little by themselves.
- **Between the two sizes it is almost even.** The choice rests on one cell, t03, that of the two only 1200 finds (`fixed` 800/100 finds it too), while 800 is one answer ahead. Another day could turn it over.
- **`table` 1200/100 has a price.** It spent the most tokens, and 7 of its 24 Runs had a search result over the size of IRIS, all on the course's corpus; no other chunking had one. In t01 the right row was in the results of both its searches, but beyond the parts shown and those it read from the Archive: the model never saw it, and answered with another value.

### Where the cells were lost

| | `fixed` 800/100 | `recursive` 800/100 | `table` 800/100 | `table` 1200/100 |
|---|---|---|---|---|
| whole in no passage, for the page without headings | n06, n07 | n06, n07 | n06, n07 | n06, n07 |
| whole in no passage, for the cut | n02, n05, t02 | n02, n05, t11 | none | none |
| whole in a passage that the search does not find | t10 | t02, t03 | t02, t03 | t02 |

n06 and n07 were foreseen: they are on the third page of the price list, which goes on with the table without its headings. In the live Reading that page has a row of empty headings, not false ones, so nothing wrong was added to the words quoted. n07 was answered rightly with every chunking, but no citation could prove which column the value is in; n06 was never answered.

### Noise

**14 of the 48 Runs on our corpus made no search**: the model asked the person for more details instead, or said that it depends. It did so for n03 and n04 with every chunking, for n02 with all but `table` 800/100, for n06 with `recursive` 800/100 and `table` 1200/100, for n10 with `fixed` 800/100. That is 4, 4, 2 and 4 Runs, in the order of the tables. It has nothing to do with the cut, since the model had not seen any passage, but it does not touch the chunkings equally: `table` 800/100 is the one it cost least. No Run on the course's corpus did so.

### Answers read by eye

All 96 were read. The rule uses the numbers above, so none of this changes the choice.

Answers with a proof that the program did not count:

| Answer | What happened |
|---|---|
| n11, `fixed` 800/100 | two rows quoted before one source: only the second, which is not the one asked, was taken as the citation |
| n11, `recursive` 800/100 | the right row, with `…` in place of a cell: those words are not in the passage as quoted |
| n09, `table` 800/100 | two quotations, then their two sources: the pairs were not recognised, and the row quoted was right |
| t04, `table` 1200/100 | the right row, written as a small table outside quotation marks |
| t02, all but `recursive` 800/100 | the documents give the value also in prose, in another document: the citation is true, but not of the cell asked |

- With the first four counted, the answers right and supported would be 14, 14, 17 and 16. With t02 too, 15, 14, 18 and 17. The rule would choose `table` 1200/100 both times.
- In t03, `recursive` 800/100 and `table` 800/100 cite the same value from another document. The question names the document it wants, so not counting them is right. Who counted these too, beside all the others, would have 15, 15, 19 and 17, and the rule would choose `table` 800/100: one more sign of how close the two sizes are.
- n05 with `fixed` and `recursive` 800/100 is no mistake of the program: the answer is right and the row is quoted, but the passage had lost its headings, which is what is being measured.
- No answer counted as right was found wrong.

### What these numbers do not say

The limits written above hold: one Run for each question, small corpora, only cells of tables. Another model, or another size of the results shown whole, could move the choice between 800 and 1200.

A heading contained in a longer one counts as that heading: a citation of the line `| Trapano a colonna | 20 € |` would support a value asked for the row `Trapano`. All the 57 supporting citations of these Runs were checked, and in none did it matter: each has the exact headings of the row and of the column, with the value under them.
