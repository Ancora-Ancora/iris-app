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

**Not measured yet.** To be written here after the live comparison: date and model; the numbers of each corpus and their sums; the rule applied step by step; the choice; the cells lost by the search and by the page without headings.
