"""Load the identity file that becomes the system prompt."""

import os
from pathlib import Path


def load_system_prompt(identity_path: str | os.PathLike[str]) -> str:
    """Read the identity file as UTF-8 (a BOM is dropped) on every call and return it stripped."""
    try:
        text = Path(identity_path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise FileNotFoundError(f"identity file not found: {identity_path}") from None
    except UnicodeDecodeError:
        raise ValueError(f"identity file is not valid UTF-8: {identity_path}") from None
    except OSError as exc:
        raise ValueError(f"cannot read identity file {identity_path}: {exc.strerror}") from None
    text = text.strip()
    if not text:
        raise ValueError(f"identity file is empty: {identity_path}")
    return text
