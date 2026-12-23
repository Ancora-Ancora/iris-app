# Live runs

Every live run is recorded here, failures included. A failed run is never retried until it passes: a new attempt is a new row.

| Date (UTC) | Provider | Change | Model | Test | Outcome | Tokens in/out | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-23 01:58 | openai | 00-first-contact | gpt-6-luna | `test_ac1_answer` | passed | 354/30 | first live run on this host, at 63dd3c2 (branch `change/web-approval`) |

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

Outcome: pending credentials. No run has been made on this host; no rows yet.

## 04-context-b: live run of a long Conversation

Test: `tests/live/test_live_long_context.py::test_long_conversation_with_a_tight_budget`, run for each Provider with credentials (a Provider without them is skipped).

```
.venv/bin/python -m pytest -m live tests/live/test_live_long_context.py -s
```

- A real model holds the 30 exchanges of `iris/harness/sample.py`, each a Run kept in one Conversation, with the "on" entry of `SAMPLE_POLICIES` at a budget of 4000 tokens (the demo's 2400 is too tight with the real identity: `SOUL.md` and the Tool declarations take about 1,490 estimated tokens, so the chat would compact about 20 times in 30 exchanges or restart in a loop). Every Run must stop `completed`; the summary requests go to the same model.
- Asserted: at least one compaction, every request (summary requests included) within the budget, and the marked instruction of the first exchange in the last request.
- Printed, not asserted (a real model may lose some), also when an exchange fails or raises, so that a failed run is recorded: peak, total, compactions, the summaries, the facts kept out of the three (locker code, date, name), and the cached tokens the provider reports (`not reported` when it does not).

Record each Provider's run as a row in the table above (Change `04-context-b`), with peak, total, facts kept and cached tokens in Notes. Failures are recorded too; a failed run is never retried until it passes.

Outcome: pending credentials. No run has been made on this host; no rows yet.
