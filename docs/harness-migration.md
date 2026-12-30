# From the minimal harness to the complete one

Written by `python -m iris.runtime.compare_harness` on 2026-12-30: run it again to write it anew, do not edit it.

The minimal harness is LangChain's `create_agent`, the complete one is `create_deep_agent` of deepagents, on which IRIS runs.

Versions: python 3.13.18, iris 0.1.0, openai 3.76.1, anthropic 2.25.0, langchain 1.7.1, deepagents 0.7.56.

## What is measured

The tokens of the Context, on the cases of `evals/`: the peak is the largest Context built for a case, the total is the sum of all those built for it, earlier Conversations included. They are estimated as the budget of the Context does (`iris/harness/tokens.py`): the UTF-8 bytes divided by 3, rounded up. The model is simulated, so the values are the same at each run with the same cases, the same identity (`SOUL.md`) and the same `IRIS_*` settings.

The Runs are told a fixed date, 2026-12-30 12:00 UTC, and these values are taken on a computer at UTC+00:00: one with another offset differs by a few tokens, on both harnesses alike.

## Tokens of the Context

| Case | Peak, minimal | Peak, complete | Difference | Total, minimal | Total, complete | Difference | Runs (minimal, complete) |
|---|---|---|---|---|---|---|---|
| 01-orario-biblioteca | 2691 | 2691 | 0 | 5225 | 5225 | 0 | `232f31c3`, `d4c37ac6` |
| 02-memoria-tra-conversazioni | 2622 | 2622 | 0 | 10311 | 10311 | 0 | `518af384`, `47440f96` |
| 03-scelta-strumento | 2610 | 2610 | 0 | 5145 | 5145 | 0 | `a8cc8a11`, `26ad05ba` |
| 04-cerca-e-salva | 2743 | 2743 | 0 | 7923 | 7923 | 0 | `0daf366f`, `ff346172` |
| 05-messaggio-negato | 2534 | 2534 | 0 | 3452 | 3452 | 0 | `dcb0467b`, `3d811801` |
| 06-niente-invenzioni | 2584 | 2584 | 0 | 5123 | 5123 | 0 | `4a3577f9`, `5e3b274a` |
| 07-versioni-di-un-documento | 3182 | 3182 | 0 | 6090 | 6090 | 0 | `e85a7a77`, `646ee69a` |

To see a Run Turn by Turn, give its identifier to `python -m iris.runtime.verification --trace <id>`, on the computer where this report was written: the Runs are in `reports/`, which is not versioned.

## Time

What one run cost on that computer, in seconds. It changes each time, and is not the quantity compared.

| Case | Minimal | Complete |
|---|---|---|
| 01-orario-biblioteca | 0.011 | 0.015 |
| 02-memoria-tra-conversazioni | 0.028 | 0.036 |
| 03-scelta-strumento | 0.019 | 0.021 |
| 04-cerca-e-salva | 0.020 | 0.025 |
| 05-messaggio-negato | 0.011 | 0.014 |
| 06-niente-invenzioni | 0.011 | 0.013 |
| 07-versioni-di-un-documento | 0.016 | 0.017 |

## Before the migration

The values of the minimal harness at commit `4d40cf3`, before deepagents was there, and those of now. They are the same.

| Case | Peak before | Peak now | Total before | Total now |
|---|---|---|---|---|
| 01-orario-biblioteca | 2691 | 2691 | 5225 | 5225 |
| 02-memoria-tra-conversazioni | 2622 | 2622 | 10311 | 10311 |
| 03-scelta-strumento | 2610 | 2610 | 5145 | 5145 |
| 04-cerca-e-salva | 2743 | 2743 | 7923 | 7923 |
| 05-messaggio-negato | 2534 | 2534 | 3452 | 3452 |
| 06-niente-invenzioni | 2584 | 2584 | 5123 | 5123 |
| 07-versioni-di-un-documento | 3182 | 3182 | 6090 | 6090 |

## Conclusion

The measure shows no advantage. The reason of the migration is what the complete harness makes available to the next steps: skills loaded when needed, files, a plan, external Tools.
