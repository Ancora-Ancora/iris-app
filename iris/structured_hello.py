"""Entry point: one question, one validated AgentResponse printed as JSON."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

from iris.config import ConfigError, load_settings
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.output_parser import (
    OutputValidationError,
    one_line,
    parse_with_retry,
    schema_instructions,
)
from iris.harness.prompt_loader import load_system_prompt
from iris.schemas.domain import AgentResponse

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_PARSER_LOGGER = "iris.harness.output_parser"


def _attempts(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="iris.structured_hello",
        description="Ask IRIS one question and get a validated structured answer.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print provider, model, identity and each attempt to stderr",
    )
    parser.add_argument("--model", help="model name (overrides IRIS_MODEL)")
    parser.add_argument("--identity", help="identity file (overrides IRIS_IDENTITY)")
    parser.add_argument(
        "--max-attempts",
        type=_attempts,
        default=2,
        help="total number of attempts to get a valid answer (default 2)",
    )
    parser.add_argument("question", nargs="+", help="the question")
    return parser.parse_args(argv)


def _now() -> datetime:
    """The current local date and time, with UTC offset, to the second."""
    return datetime.now().astimezone().replace(microsecond=0)


def build_messages(identity: str, question: str, now: datetime) -> list[dict[str, str]]:
    system = (
        f"{identity}\n\n"
        f"{schema_instructions(AgentResponse)}\n\n"
        f"Current date and time: {_WEEKDAYS[now.weekday()]} {now.isoformat()}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    question = " ".join(args.question)
    logger = logging.getLogger(_PARSER_LOGGER)
    handler = None
    saved_level = logger.level
    try:
        settings = load_settings({"model": args.model, "identity": args.identity})
        provider = create_provider(settings)
        identity = load_system_prompt(str(settings.identity_path))
        if args.verbose:
            print(
                f"[provider={settings.provider} model={settings.model} "
                f"identity={settings.identity_label}]",
                file=sys.stderr,
            )
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("[%(message)s]"))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        result = parse_with_retry(
            provider,
            build_messages(identity, question, _now()),
            AgentResponse,
            max_attempts=args.max_attempts,
        )
    except (ConfigError, FileNotFoundError, ValueError, ProviderError, OutputValidationError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    finally:
        if handler is not None:
            logger.removeHandler(handler)
        logger.setLevel(saved_level)
    print(result.model_dump_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
