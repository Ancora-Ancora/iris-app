# Live runs

Every live run is recorded here, failures included. A failed run is never retried until it passes: a new attempt is a new row.

| Date (UTC) | Provider | Change | Model | Test | Outcome | Tokens in/out | Notes |
|---|---|---|---|---|---|---|---|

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
