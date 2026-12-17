# iris-app

IRIS is a personal and office agentic assistant, built one step at a time. At the first step
(`00-first-contact`) you ask one question on the command line, IRIS sends it to a language model
through a provider-neutral gateway, with its identity (`SOUL.md`) as system prompt, and prints
one answer.

At this step (`01-structured-output`) IRIS can also answer with data other code can use: the
model's text is validated against a declared schema (`AgentResponse`: a message, the actions it
proposes and whether they need approval), and when it does not conform the model is told what was
wrong and asked again, up to a limit. The `actions` are only proposals: nothing executes them.
A deterministic mock backend (notes, reminders, contacts) is the store the next steps will act on.

## Setup

Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

Where `ensurepip` is missing (as on some Debian/Ubuntu hosts) or `python3` is 3.14, create the
environment with uv instead of the first command:

```bash
uv venv --seed --python 3.13 .venv
```

On our development host Python 3.14.4 crashes at random (segmentation fault in the garbage
collector, with or without IRIS code); the same suite on 3.13 does not.

As an alternative to the editable install, `pip install -r requirements.txt` installs the
dependencies (`openai`, `anthropic`, `pydantic`, `jsonschema`, `pytest`).

Runtime dependencies: `openai`, `anthropic`, `pydantic`, `jsonschema`. Dev dependency: `pytest`. Nothing else.

## Configuration

```bash
cp .env.example .env     # then edit .env; it is git-ignored, never commit it
```

| Setting | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | none (required for `openai`) | API key of the OpenAI provider |
| `ANTHROPIC_API_KEY` | none | API key of the Anthropic provider; if unset, the Anthropic SDK's own credential chain applies (`ANTHROPIC_AUTH_TOKEN` in the environment, not in `.env`, or a sign-in made with `ant auth login`) |
| `IRIS_MODEL` | per provider: `gpt-6-luna` for `openai`, `claude-opus-5-5` for `anthropic` | model name |
| `IRIS_IDENTITY` | the project's `SOUL.md`, whatever the current directory | identity file; an explicit relative path is resolved against the current directory |
| `IRIS_PROVIDER` | `openai` | provider name in the gateway registry |

Precedence, highest first: command-line option > environment variable > `.env` > default.
An empty value counts as unset (the next source applies).

`.env` format: `KEY=VALUE` lines; `#` comments and blank lines are ignored; matching single or
double quotes around a value are stripped; no variable expansion. The value keeps everything
after the first `=`. Not supported: an `export ` prefix (the line `export KEY=x` does not set
`KEY`) and inline comments (`KEY=x # note` has the value `x # note`). The `.env` file is read
from the current directory and never alters `os.environ`. No credential is ever stored in the
repo: `.env.example` holds placeholders only.

### Using Claude

Set `IRIS_PROVIDER=anthropic` (in `.env`, the environment, or the `.env.example` comment). Credentials:
`ANTHROPIC_API_KEY` in `.env` or the environment, or a sign-in made with `ant auth login`, using
Anthropic's `ant` CLI (installed per https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).
With none of them, the command prints one `iris: ...` line naming `ANTHROPIC_API_KEY` and
`ant auth login`. When switching provider, leave `IRIS_MODEL` unset (the provider's default
applies) or pass `--model`: a model name of one vendor is not valid for the other.

## Usage

```bash
.venv/bin/python -m iris.llm_hello "Chi sei?"
.venv/bin/python -m iris.llm_hello --verbose "Chi sei?"      # provider, model, identity and tokens on stderr
.venv/bin/python -m iris.llm_hello --model gpt-6.1-sol "Chi sei?"
.venv/bin/python -m iris.llm_hello --identity tests/fixtures/identity_a.md "Chi sei?"
.venv/bin/python -m iris.llm_hello --identity tests/fixtures/identity_b.md "Chi sei?"
```

The two fixture identities make the same question answered differently: A declares the marker
`PERSONALE`, B declares `UFFICIO`. An unquoted question is joined with spaces. On a configuration
or provider error the command prints one `iris: ...` line on stderr and exits 1. Without a key it
fails before any network call.

Structured answer (`01-structured-output`): like `llm_hello`, it needs a provider and its key.

```bash
.venv/bin/python -m iris.structured_hello "Ricordami di chiamare Marta domani alle 10"
.venv/bin/python -m iris.structured_hello --verbose --max-attempts 3 "Ricordami di chiamare Marta"
```

It prints one JSON object on stdout and nothing else: `message`, `actions` (what IRIS proposes to
do, never done by the command) and `needs_approval`. The system message holds the identity, the
instructions for the answer's shape and the current local date and time with its UTC offset and
weekday, so relative dates ("domani") can be resolved. If the answer does not conform, the model is
asked again with the error, up to `--max-attempts` attempts in total (2 by default; a value below 1
or not a number is a usage error, exit 2, and sends no request). `--model` and `--identity` work
as for `llm_hello`; `--verbose` prints on stderr the provider, model and identity, then one line
per attempt. When no valid answer comes within the limit, the command prints one `iris: no valid
AgentResponse after N attempts (tokens ...): <last error>` line on stderr, nothing on stdout, and
exits 1; other errors behave as for `llm_hello`.

The correction loop demo needs no key and no network.

```bash
.venv/bin/python -m iris.demo_recupero            # one bad answer, then a valid one
.venv/bin/python -m iris.demo_recupero esempi     # 12 answers: which the parser accepts or refuses
.venv/bin/python -m iris.demo_recupero esaurito   # every attempt fails: OutputValidationError
```

Mock backend: the same operations give the same results, no key needed.

```bash
.venv/bin/python -m iris.mock_backend             # runs a fixed sequence twice; prints "Identical results: True"
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests never hit the network. Live tests (marked `live`, in `tests/live/test_live.py`) call the
real model, run once per provider (`openai`, `anthropic`), skip a provider without credentials,
are excluded by default, and run only on request:

```bash
.venv/bin/python -m pytest -m live
```

Two live tests cover the structured output (`spec-01`): `test_structured_answer` runs
`python -m iris.structured_hello --verbose` on a real question and checks that stdout validates as
an `AgentResponse`; `test_forced_correction` forces a non-conforming first answer, then checks that
the real model corrects it on the retry (exactly one real call), printing model, tokens and finish
reason for the run log.

Every live run is recorded in `docs/live-runs.md`, failures included.

## Requirement map

Course spec: `spec-00_first_contact.md` (change `00-first-contact`).

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 / AC1 | entry point answers a question from the command line | `iris/llm_hello.py` | `tests/test_llm_hello.py::test_answer_printed`, `::test_unquoted_question_is_joined`; live: `tests/live/test_live.py::test_ac1_answer` |
| R2 / AC2 | common provider interface; the caller names no vendor | `iris/harness/gateway.py`, `iris/providers/openai_provider.py`, `iris/providers/anthropic_provider.py` | `tests/test_gateway.py` (`test_llm_provider_is_abstract`, `test_registered_provider_is_created_with_settings`, `test_importing_gateway_imports_no_vendor`, `test_anthropic_entry_is_lazy`), `tests/test_llm_hello.py::test_entry_point_references_no_vendor`, `::test_second_provider_needs_no_caller_change`, `tests/test_openai_provider.py::test_created_through_registry` |
| R3 / AC3 | canonical response: content, tool calls, usage, finish reason | `iris/schemas/llm.py`, translation in `iris/providers/openai_provider.py` | `tests/test_schemas.py::test_response_holds_content_usage_and_finish`, `tests/test_openai_provider.py::test_completed_answer_normalized`, `::test_truncated_maps_to_length`, `::test_filtered_maps_to_content_filter`, `::test_unknown_status_maps_to_other` |
| R4 / AC4 | identity from a versioned file into the system prompt | `iris/harness/prompt_loader.py`, `SOUL.md` | `tests/test_prompt_loader.py`, `tests/test_identity_files.py`, `tests/test_llm_hello.py::test_identity_content_in_system_prompt` |
| R5 / AC5 | replacing the identity changes behaviour, same code (PERSONALE vs UFFICIO) | `tests/fixtures/identity_a.md`, `identity_b.md` | `tests/test_llm_hello.py::test_two_identities_two_prompts`, `::test_edited_identity_picked_up`, `::test_identity_override`; live: `tests/live/test_live.py::test_ac5_markers` |
| R6 / AC6 | credentials and settings from configuration, none in the repo | `iris/config.py`, `.env.example`, `.gitignore` | `tests/test_config.py`, `tests/test_repository.py`, `tests/test_llm_hello.py::test_starts_from_env_file`, `::test_no_key_anywhere`, `tests/test_openai_provider.py::test_missing_key_fails_before_client` |
| `anthropic-provider` | Anthropic provider, per-provider settings, live runs per provider | `iris/providers/anthropic_provider.py`, `iris/config.py`, `tests/live/` | `tests/test_anthropic_provider.py`, `tests/test_config.py`, `tests/test_llm_hello.py`, `tests/test_live_collection.py` |

Course spec: `spec-01_structured_output.md` (change `01-structured-output`). The acceptance
criteria proven against a real model cite the live tests.

| Id | Requirement | Code | Tests |
|---|---|---|---|
| R1 / AC6 | declared domain schemas (notes, reminders, contacts, the agent's answer); no mandatory field left unset | `iris/schemas/domain.py` | `tests/test_domain.py` (`test_valid_example_is_accepted`, `test_every_field_is_mandatory`, `test_null_is_refused`, `test_unknown_field_is_refused`) |
| R2 / AC1, AC2 | model text converted to the declared form; a non-conforming text gives a descriptive error, never an unhandled exception | `iris/harness/output_parser.py` (`parse`, `schema_instructions`) | `tests/test_output_parser.py` (`test_conforming_output`, `test_malformed_text_returns_an_error`, `test_parse_never_raises`, `test_schema_instructions`); live: `tests/live/test_live.py::test_structured_answer` |
| R3 / AC3 | retry with the error message in the context sent to the model | `iris/harness/output_parser.py` (`parse_with_retry`), `iris/structured_hello.py` | `tests/test_parse_with_retry.py` (`test_corrected_at_the_second_attempt`, `test_earlier_errors_stay_in_context`), `tests/test_structured_hello.py::test_corrected_answer`, `tests/test_demo_recupero.py::test_default`; live: `tests/live/test_live.py::test_forced_correction` |
| R4 / AC4 | attempts limited and configurable; the failure propagates | `iris/harness/output_parser.py` (`OutputValidationError`), `iris/structured_hello.py` (`--max-attempts`) | `tests/test_parse_with_retry.py` (`test_limit`, `test_default_limit`, `test_invalid_limit`), `tests/test_structured_hello.py` (`test_max_attempts`, `test_invalid_max_attempts`, `test_exhausted`), `tests/test_demo_recupero.py::test_exhausted` |
| R5 | local store of notes, reminders and contacts, starting from a known state | `iris/mock_backend/store.py`, `iris/mock_backend/seed.py` | `tests/test_store.py` (`test_initial_content`, `test_new_note`, `test_new_reminder`, `test_new_contact`) |
| R6 / AC5 | same initial state and operations, same results | `iris/mock_backend/store.py`, `iris/mock_backend/__main__.py` | `tests/test_store.py` (`test_repeated_sequence`, `test_reset`), `tests/test_mock_backend_main.py::test_identical` |
| structured command | `iris.structured_hello` prints the validated answer as JSON | `iris/structured_hello.py` | `tests/test_structured_hello.py` |
