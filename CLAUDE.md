# iris-app: instructions for coding agents

Python code repo of IRIS. Specs, ADRs and the roadmap live in the orchestrator repo, not here.
Everything written here (code, comments, docs, commits) is in English.

## Commands

```bash
python3 -m venv .venv                  # where ensurepip is missing or python3 is 3.14 (3.14.4 crashes at random on the dev host): uv venv --seed --python 3.13 .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest -q          # unit tests, no network
.venv/bin/python -m pytest -m live     # live tests, real model: only on request
.venv/bin/python -m iris.llm_hello "Chi sei?"    # run (needs OPENAI_API_KEY, or for IRIS_PROVIDER=anthropic ANTHROPIC_API_KEY / an `ant auth login` sign-in); --verbose, --model, --identity
.venv/bin/python -m iris.structured_hello "Ricordami di chiamare Marta"   # validated JSON answer (same credentials); --verbose, --model, --identity, --max-attempts
.venv/bin/python -m iris.demo_recupero  # correction loop demo, no key, no network; also: esempi, esaurito
.venv/bin/python -m iris.mock_backend   # mock store determinism check, no key
```

Configuration: `OPENAI_API_KEY` (or `ANTHROPIC_API_KEY`, or an `ant auth login` sign-in, for
`IRIS_PROVIDER=anthropic`), `IRIS_MODEL` (defaults per provider: `gpt-6-luna` for `openai`,
`claude-opus-5-5` for `anthropic`), `IRIS_IDENTITY` (default `SOUL.md`), `IRIS_PROVIDER` (default
`openai`); precedence CLI > environment > `.env` > default;
an empty value counts as unset. See `README.md`.

## Rules

- Tests never hit the network. Use `tests/fakes.py` (`FakeProvider`) or an injected fake client.
- Live runs only on request. Record every run in `docs/live-runs.md`, failures included; never
  retry a failed run until it passes (a new attempt is a new row).
- Dependencies are limited to `openai`, `anthropic` (ADR-0003), `pydantic` v2 (ADR-0004: domain
  schemas and output validation) and `jsonschema` (ADR-0005: tool arguments), all runtime, and
  `pytest` (dev). No dotenv or agent framework.
- Fixed course contracts, never rename or change signatures: `LLMProvider.complete(messages,
  tools=None) -> LLMResponse` (`iris/harness/gateway.py`); `LLMResponse`, `ToolCall`, `Usage`
  (`iris/schemas/llm.py`); `load_system_prompt(identity_path: str) -> str`
  (`iris/harness/prompt_loader.py`); `iris/llm_hello.py`; `SOUL.md`; `Note`, `Reminder`,
  `Contact`, `AgentResponse` (`iris/schemas/domain.py`), `parse`, `parse_with_retry`,
  `OutputValidationError` (`iris/harness/output_parser.py`), `Store`
  (`iris/mock_backend/store.py`) and the seed (`iris/mock_backend/seed.py`).
- Our own names, not fixed by the course but relied on by later steps: `Schema`
  (`iris/schemas/domain.py`), `VALID` (`tests/examples.py`) and `NotFoundError`
  (`iris/mock_backend/store.py`).
- Callers (`iris/llm_hello.py`, `iris/structured_hello.py`) never name a vendor; vendor code and translation stay in
  `iris/providers/`.
- No credential in any versioned file; `.env` is git-ignored.
