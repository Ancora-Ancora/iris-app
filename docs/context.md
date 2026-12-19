# The Context of a long Conversation

IRIS holds one Conversation over many requests. Every request to the model carries the
Conversation so far, so it grows until it no longer fits the Context budget
(`IRIS_CONTEXT_MAX_TOKENS`). Two reductions keep it within the budget, and neither loses anything
for good: what they remove is first saved in the Archive, whole, and read back with `read_archive`.

## What is Protected

These survive every reduction word for word:

- the identity and the always-present texts of the policy, for the whole Conversation: they say who IRIS is, and every request starts from them;
- the request in progress and its goal, until its Run ends: the model must still see what it is asked to do, and a Restart goes on from that goal;
- the messages the person marked (`!text` in `iris.chat`), for the whole Conversation: the person asked for them to be kept, so they are never summarised away. An unmarked request is Protected only while its Run is in progress, and stops being Protected when the Run ends;
- every Turn in which a critical call was performed or denied, whole, without anybody marking it, for the whole Conversation: what IRIS did or was refused to do on a critical call must stay as it happened.

The rest (older requests, answers, calls and results that are not Protected, and an earlier summary)
may be replaced. A group, that is an answer with its calls and all their outcomes, is kept or
replaced whole; a call still waiting for its outcome is never separated from it.

## Compaction

When the Context with the Tools offered exceeds the configured share of the budget
(`IRIS_COMPACT_THRESHOLD`, default 0.8), the older part is replaced by one summary written by the
model. The configured number of most recent messages (`IRIS_KEEP_RECENT`, default 6) stays as it
is. The summary comes right after the identity, carries the references of what it replaced, which
the program writes, and absorbs an earlier summary. A share of 1 switches compaction off. A summary
that cannot be had, or is not shorter, changes nothing and logs a warning. The summary requests are
counted apart (the `summaries` column) and do not enter the Run's limits.

## Restart

When the Context still exceeds the budget after compaction, between Turns and with no call waiting
for its outcome, the next request starts from a clean Context: the identity, a Handoff, the
Protected messages and the request in progress. The Context left behind is archived whole and the
Handoff names its reference. The Run keeps its identifier and its Turns, and no Tool runs twice.

The Handoff lists what was done and what was produced from the recorded outcomes, one short line
per call (`done`, `denied` or `failed`), never from the model. What is left comes from the model
and is marked as its estimate, or as not available when the summary fails. If even the clean Context
does not fit, the request is not sent and the Run stops as `error`.

## Comparison on the sample Conversation

`python -m iris.demo_contesto` runs the 30 exchanges of `iris/harness/sample.py` with a scripted
model, once per configuration. The first exchange is a marked instruction; three facts (a locker
code, a date, a name) are told at different points among minor ones; the last question asks for
the three. This is the output of the command, and a test checks that this document holds it:

| configuration | budget | share | recent | requests | total | peak | reused | compactions | restarts | summaries | facts kept |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off | 100000 | 1 | 6 | 30 | 57752 | 2856 | 54896 | 0 | 0 | 0+0 | 3 of 3 |
| on | 2400 | 0.8 | 6 | 30 | 46301 | 1888 | 42763 | 2 | 0 | 1700+247 | 3 of 3 |
| on, aggressive | 2400 | 0.7 | 2 | 30 | 42464 | 1667 | 38953 | 3 | 0 | 2187+368 | 2 of 3 |

Configuration "on, aggressive": first fact lost "4817"; no request holds it after exchange 25 of 30; still in the archive at arc-1, arc-2, arc-3.

`reused` is the sum, over the requests, of the tokens that repeat the previous request from its
start (what a provider can serve from its cache). It drops right after a compaction, which rewrites
the beginning of the Conversation. `summaries` is the input plus the output tokens of the summary
requests, estimated.

The point where the fact is lost belongs to the simulated summary, not to a real model: it copies
the sentences marked as facts, newest first, up to a fixed length, so what is cut depends only on
when a configuration compacts, and is the same at every run. A real model summarises differently:
a Live run, kept apart from the tests (see `docs/live-runs.md`), holds the same Conversation with a
real model and the "on" policy at a budget of 4000 tokens, since the real identity and the Tool
declarations alone take about 1,490 estimated tokens; the table above stays at 2400. The measures are
printed also when an exchange fails. In every case the lost fact is not
gone: it is in the Archive at the reference named above, and the model can read it back.

`python -m iris.demo_contesto ripartenza` shows a Restart: a scripted Run saves a note and reads
parts of a log until the Context no longer fits, then goes on from the clean Context and answers.
It prints the Handoff as the model receives it, the number of Restarts and the peak against the
budget.
