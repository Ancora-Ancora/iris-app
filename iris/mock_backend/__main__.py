"""Determinism check: `python -m iris.mock_backend` runs one fixed sequence twice and compares."""

import json
from datetime import datetime, timedelta, timezone

from iris.mock_backend.store import Store

_DUE = datetime(2026, 2, 1, 9, 0, tzinfo=timezone(timedelta(hours=1)))


def _run(store: Store) -> list:
    """Apply the fixed sequence and return every operation's result, plus the final snapshot."""
    results = [
        store.add_note("Book the dentist", ["health"]),
        store.add_reminder("Renew the passport", _DUE),
        store.complete_reminder("reminder-1"),
        store.add_contact("Anna Neri", "email", "anna.neri@example.com"),
        store.search_notes("dentist"),
        store.list_reminders(),
    ]
    dumped = [
        [i.model_dump(mode="json") for i in r] if isinstance(r, list) else r.model_dump(mode="json")
        for r in results
    ]
    return [*dumped, store.snapshot()]


def main() -> int:
    store = Store()
    first = _run(store)
    store.reset()
    second = _run(store)
    print(json.dumps(first[-1], indent=2, ensure_ascii=False))
    identical = first == second
    print(f"Identical results: {identical}")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
