"""The current local date and time, and the line that tells it to the model."""

from datetime import datetime

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def local_now() -> datetime:
    """The current local date and time, with UTC offset, to the second."""
    return datetime.now().astimezone().replace(microsecond=0)


def date_line(now: datetime) -> str:
    """`Current date and time: Thursday 2026-12-17T22:00:00+01:00`."""
    return f"Current date and time: {_WEEKDAYS[now.weekday()]} {now.isoformat()}"
