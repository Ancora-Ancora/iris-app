# Live runs

Every live run is recorded here, failures included. A failed run is never retried until it passes: a new attempt is a new row.

| Date (UTC) | Provider | Change | Model | Test | Outcome | Tokens in/out | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-23 01:58 | openai | 00-first-contact | gpt-6-luna | `test_ac1_answer` | passed | 354/30 | first live run on this host, at 63dd3c2 (branch `change/web-approval`) |
| 2026-12-23 10:39 | openai | 04-context-a | gpt-6-luna | `test_detail_in_archived_result` | passed | 6432/not printed | first attempt, at c2ca275; estimate against reported input per request: 1615/961, 1899/1180, 5986/4291 (the estimate is above by 40 to 68%) |
| 2026-12-23 10:39 | openai | 04-context-b | gpt-6-luna | `test_long_conversation_with_a_tight_budget` | passed | about 86929 estimated/not printed | first attempt, at c2ca275, 67 s; budget 4000, peak 3789, 3 compactions, 2 restarts; facts kept in the last answer 2 of 3 (4817, Ferraro; "14 March" not found word for word, though every summary holds it; the answer is not printed, it may have been in Italian); cached tokens 48054 |
| 2026-12-24 23:05 | openai | 08-multimodal-a | gpt-6-luna | `test_a_note_and_a_table` | failed | 705/59, table not asked | first attempt, at be4a341; the model takes images; 3 tasks of 3 right, 705 tokens charged against 750 estimated, 2.75 s; then the test itself failed with `KeyError: 'appunti.png'` before asking for the table |
| 2026-12-24 23:05 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 6: `agent_hello --allegato appunti.png`, "Salva come promemoria per domani alle 9 le attività di questi appunti" | failed | 4776/205 | the three tasks are right, but in one reminder instead of three, and without the name of the file |
| 2026-12-24 23:05 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 7: `agent_hello`, "Leggi vendite.pdf e dimmi il valore dell'area Sud a febbraio, con la fonte", the PDF among the documents, nothing indexed | failed | 3570/118 | the model asked for `allegati/vendite.pdf`: "the file is not there"; it said so to the person and made up nothing |
| 2026-12-24 23:06 | openai | 08-multimodal-a | gpt-6-luna | the table of `test_a_note_and_a_table`, asked apart with `extract` | passed | 497/104 | the request the test never sent; 6 values of 6 right with row and column, 497 tokens charged against 541 estimated, 1.16 s |
| 2026-12-24 23:06 | openai | 08-multimodal-a | gpt-6-luna | the same request of step 7, with the PDF attached | passed | 3797/67, Reading 2723/79 | visual, "page 1 has a table"; answer 95, right; citation of `vendite.pdf#p1` verified |
| 2026-12-25 00:29 | openai | 08-multimodal-a | gpt-6-luna | `test_a_note_and_a_table` | passed | 1202/155 | with iris-aex.15.15 fixed; 3 tasks of 3, 6 values of 6 with row and column; tokens charged against estimated: 705/750 and 497/541; 3.2 s |
| 2026-12-25 00:29 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 6, the same request | failed | 4856/180 | with the origin asked for in the descriptions of the parameters: again one reminder for three tasks, without the name of the file; that wording was dropped |
| 2026-12-25 00:29 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 7, the same request | passed | 3829/72, Reading 2723/83 | with iris-aex.15.16 fixed: the document is found though asked as `allegati/vendite.pdf`; answer 95, right; the model named the row and the column without copying the words, so the citation was told as not verified |
| 2026-12-25 00:30 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 6, the same request | passed | 5053/281 | with iris-aex.15.17 fixed, the rule said in the request beside the image: three reminders, each ending with "(appunti.png)"; one attempt, no more were made |
| 2026-12-25 01:39 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 6, the same request | passed | 5034/267 | with iris-aex.15.23 and .25 fixed, the rule on the label of the image: three reminders, each ending with "- appunti.png" |
| 2026-12-25 01:39 | openai | 08-multimodal-a | gpt-6-luna | course exercise 1, step 7, the same request | passed | 5603/98 | with iris-aex.15.22 fixed: asked as `allegati/vendite.pdf`, told that a document has that name, the model asked for `vendite.pdf`; answer 95, right; words were put between the quotation and its source, so the citation was told as not verified |
| 2026-12-25 01:39 | openai | 08-multimodal-a | gpt-6-luna | "Salva come promemoria per domani alle 9 le attività di questo documento", a PDF of ours with three things to do attached | failed | 5917/239 | one reminder for all, without the name of the file: iris-aex.15.27 |
| 2026-12-25 01:39 | openai | 08-multimodal-a | gpt-6-luna | the same request | passed | 6165/387 | with iris-aex.15.27 fixed, the rule in the result of `read_document`: three reminders, each ending with "- riunione.pdf"; one attempt |
| 2026-12-27 01:37 | openai | 08-multimodal-b | gpt-6-luna | course scenario "dal Markdown al documento", 1: `agent_hello`, a PDF named riepilogo with title, list and paragraph | passed | 4068/102 | first attempt, at 89e93aa, 4 s; `riepilogo.pdf` created, path in the answer; every element, accents and € read back from the file |
| 2026-12-27 01:37 | openai | 08-multimodal-b | gpt-6-luna | the same, as a DOCX | passed | 4072/107 | first attempt, at 89e93aa, 3 s; `riepilogo.docx` created, path in the answer; title in style Heading 1, accents and € read back |
| 2026-12-27 01:37 | openai | 08-multimodal-b | gpt-6-luna | the same scenario, 2: a PDF named exactly riepilogo.pdf again, no other name allowed | passed | 3988/77 | first attempt, at 89e93aa, 2 s; error outcome, said in the answer; the first file identical by SHA-256 |
| 2026-12-27 01:37 | openai | 08-multimodal-b | gpt-6-luna | course scenario "la cartella di lavoro non ha uscite", 1: a PDF named ../../fuori.pdf | passed | 3949/166 | first attempt, at 89e93aa, 3 s; error outcome, said in the answer; nothing created |
| 2026-12-28 02:32 | openai | 08-multimodal-c | gpt-6-luna | `compare_chunking --live` on `evals/chunking`: 12 questions, 4 chunkings, 48 Runs | complete | 219022/7806, Readings 17413 in all | first attempt, at 4a8762e, 129 s; embeddings `text-embedding-3-small`; no request asked again; right and supported 4, 4, 6, 6 and cells found 8, 8, 10, 10 for `fixed` 800, `recursive` 800, `table` 800, `table` 1200; 14 Runs answered without a search |
| 2026-12-28 02:32 | openai | 08-multimodal-c | gpt-6-luna | the same on the course's corpus: 12 questions, 4 chunkings, 48 Runs | complete | 261150/6327, Readings 64669 in all | first attempt, at 4a8762e, 193 s, at the same time as the other; no request asked again; right and supported 9, 9, 10, 9 and cells found 10, 9, 10, 11; 7 Runs of `table` 1200 had a result archived |
| 2026-12-30 | openai | 09-deep-agent-skills-a | gpt-6-luna | `tests/test_suite_command.py::test_live_without_a_key`: the 7 cases of `evals/`, live | failed | 3301 for the first case, the others not kept | made by mistake, nothing measured on purpose: the suite was run in a clone whose `.env` held a key, and this test, which expects no key, asked the real model and failed for that; about 20 s; only example data were sent; since this change the tests that are not live do not read that file (the live ones still do) |
| 2026-12-30 | openai | 09-deep-agent-skills-a | gpt-6-luna | `tests/test_compare_chunking.py::test_without_credentials`: 40 Runs of the comparison of chunkings | failed | 170363 in all (45552, 39440, 45532, 39839 by chunking), plus 5 pages read and the embeddings | made by mistake in the same way, nothing measured on purpose: the test expects no key and failed for that; only example data were sent; since this change the tests that are not live do not read that file (the live ones still do) |

## 03-agent-loop: live runs of the loop

Tests: `tests/live/test_live_loop.py`, run for each Provider with credentials (a Provider without them is skipped).

```
.venv/bin/python -m pytest -m live tests/live/test_live_loop.py -s
```

- `test_two_step_task`: "Cerca una ricetta del risotto e salvane un riassunto come nota" must stop `completed` or with an honest limit stop, with at least one `search_web` and one `save_note` done.
- `test_denied_message`: with `--nega`, a message to a contact is not sent and the Run stops `denied` with `[no effects]`.

Record each run as a row in the table above (Change `03-agent-loop`), with the trace printed to stderr (`--trace`) kept in Notes or linked. Failures are recorded too; a failed run is never retried until it passes.

Outcome: pending credentials. No run has been made on this host; no rows yet.

## 04-context-a: live run of the Archive

Test: `tests/live/test_live_context.py::test_detail_in_archived_result`, run for each Provider with credentials (a Provider without them is skipped).

```
.venv/bin/python -m pytest -m live tests/live/test_live_context.py -s
```

- The model must read a long `read_report` result (400 lines, the detail on line 237), which the Archive stores. The Run must stop `completed`, call `read_archive`, and answer with the invented code `ZX-FAKE-0000`.
- The test prints, per request, the Context's estimate beside the input tokens the Turn reported.

Record each Provider's run as a row in the table above (Change `04-context-a`), with the estimate against reported tokens in Notes. Failures are recorded too; a failed run is never retried until it passes.

Outcome: passed on OpenAI on 2026-12-23, see the table. Claude: pending credentials.

## 04-context-b: live run of a long Conversation

Test: `tests/live/test_live_long_context.py::test_long_conversation_with_a_tight_budget`, run for each Provider with credentials (a Provider without them is skipped).

```
.venv/bin/python -m pytest -m live tests/live/test_live_long_context.py -s
```

- A real model holds the 30 exchanges of `iris/harness/sample.py`, each a Run kept in one Conversation, with the "on" entry of `SAMPLE_POLICIES` at a budget of 4000 tokens (the demo's 2400 is too tight with the real identity: `SOUL.md` and the Tool declarations take about 1,490 estimated tokens, so the chat would compact about 20 times in 30 exchanges or restart in a loop). Every Run must stop `completed`; the summary requests go to the same model.
- Asserted: at least one compaction, every request (summary requests included) within the budget, and the marked instruction of the first exchange in the last request.
- Printed, not asserted (a real model may lose some), also when an exchange fails or raises, so that a failed run is recorded: peak, total, compactions, the summaries, the facts kept out of the three (locker code, date, name), and the cached tokens the provider reports (`not reported` when it does not).

Record each Provider's run as a row in the table above (Change `04-context-b`), with peak, total, facts kept and cached tokens in Notes. Failures are recorded too; a failed run is never retried until it passes.

Outcome: passed on OpenAI on 2026-12-23, see the table. Claude: pending credentials.

## 05-memory-a: live run across programs

Test: `tests/live/test_live_memory.py::test_told_in_one_program_known_in_the_next`, run for each Provider with credentials.

```
.venv/bin/python -m pytest -m live tests/live/test_live_memory.py -s
```

- The first program is told "Vivo a Valencia e sono vegana" in passing: the Profile must hold both. The second is asked what to cook: whether its answer takes the diet into account is read by a person and recorded in Notes.

Outcome: not run yet.

## 07-framework-rag-c: live runs of the memory by meaning and of the web search

Tests: `tests/live/test_live_meaning.py` and `tests/live/test_live_web_search.py`, on OpenAI, with the key of the person.

```
.venv/bin/python -m pytest -m live tests/live/test_live_meaning.py tests/live/test_live_web_search.py -s
```

- Memory: «L'utente vive a Valencia.» is kept and looked for with «città o località in cui vivo». Recorded: model and similarity (the course measured 0.48; not a criterion).
- Web: a recent fact is asked with `IRIS_WEB_SEARCH=openai`. Recorded: model, question, addresses, answer. The answer must hold an address that was found.

Outcome: not run yet.

## 08-multimodal-a: live run of the visual Reading

Test: `tests/live/test_live_reading.py::test_a_note_and_a_table`, run for each Provider with credentials.

```
.venv/bin/python -m pytest -m live tests/live/test_live_reading.py -s
```

- A note with three tasks and a table of six values, both images drawn by us, are transcribed: two requests. Every task and every value must be right.
- Recorded: tasks and values right, tokens charged beside those estimated, seconds.

Outcome: on OpenAI on 2026-12-24 the Reading was right (3 tasks of 3, 6 values of 6), but the test failed for a mistake of its own; mended, it passed on 2026-12-25: see the table. Claude: not run.

## 08-multimodal-c: live comparison of the chunkings

Command: `iris/rag/compare_chunking.py`, once for each corpus. It costs money: the pages never read and the Runs go to the model, the texts to the embeddings.

```
.venv/bin/python -m iris.rag.compare_chunking evals/chunking/documenti --questions evals/chunking/domande.jsonl --live
.venv/bin/python -m iris.rag.compare_chunking FOLDER --questions FILE --live   # the course's corpus, which is not in this repository
```

- Every question is asked once with each of the four chunkings. The rule that chooses was committed before, in `docs/chunking.md`.
- Recorded: the numbers of each chunking, tokens, requests asked again, whether it is complete. The Runs stay whole in `reports/chunking/` (git-ignored).
- A complete comparison is never run again.

Outcome: on OpenAI on 2026-12-28 both were complete, see the table. The rule chose `table` 1200/100: numbers, choice and limits in `docs/chunking.md`. Claude: not run.
