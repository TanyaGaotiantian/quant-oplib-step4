"""ISO observation dates and calendar month indexing for the native backend."""

from bisect import bisect_right
from calendar import monthrange
from datetime import date, datetime, time, timezone


def timestamp(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, time.min)
    if not isinstance(value, datetime):
        raise ValueError("expected ISO date or timestamp")
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def wire_timestamp(value):
    # Keep caller-supplied ISO text, including sub-microsecond fractions.
    if value is None or isinstance(value, str):
        return value
    return timestamp(value).isoformat()


def calendar_lag_indices(dates, months):
    if type(months) is not int or months < 1:
        raise ValueError("months must be a positive integer")
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError("calendar index requires strictly increasing dates")
    result = []
    for i, day in enumerate(dates):
        year, month = divmod(day.year * 12 + day.month - 1 - months, 12)
        if year < 1:
            result.append(None)
            continue
        last = monthrange(year, month + 1)[1]
        target_day = last if day.day == monthrange(day.year, day.month)[1] else min(day.day, last)
        previous = bisect_right(dates, date(year, month + 1, target_day), hi=i) - 1
        result.append(previous if previous >= 0 else None)
    return result
