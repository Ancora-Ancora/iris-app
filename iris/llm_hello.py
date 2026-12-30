"""Entry point: one question from the command line, one call through the Gateway."""

from __future__ import annotations

import argparse
import sys

from iris.config import ConfigError, load_settings
from iris.harness.gateway import ProviderError, create_provider
from iris.harness.output_parser import one_line
from iris.modes import open_mode


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="iris.llm_hello", description="Ask IRIS one question.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print provider, model, identity and token usage to stderr",
    )
    parser.add_argument("--model", help="model name (overrides IRIS_MODEL)")
    parser.add_argument("--identity", help="identity file (overrides IRIS_IDENTITY)")
    parser.add_argument("question", nargs="+", help="the question")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    question = " ".join(args.question)
    try:
        settings = load_settings({"model": args.model, "identity": args.identity})
        provider = create_provider(settings)
        mode = open_mode(settings, skills=False)
        response = provider.complete(
            [{"role": "system", "content": mode.prompt}, {"role": "user", "content": question}]
        )
    except (ConfigError, FileNotFoundError, ValueError, ProviderError) as error:
        print(f"iris: {one_line(str(error))}", file=sys.stderr)
        return 1
    print(response.content)
    if args.verbose:
        print(
            f"[provider={settings.provider} model={settings.model} "
            f"mode={mode.name} identity={mode.identity_label} "
            f"tokens in={response.usage.input_tokens} out={response.usage.output_tokens} "
            f"finish={response.finish_reason}]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
