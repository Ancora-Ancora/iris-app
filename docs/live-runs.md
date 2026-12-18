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
