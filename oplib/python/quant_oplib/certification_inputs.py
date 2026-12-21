"""Input snapshots for certified evaluation."""

from collections.abc import Mapping
from datetime import date, datetime, time, timezone
from decimal import Decimal
from fractions import Fraction
from math import isfinite

from .certification_reference import Cell, Interval, problem


def decimal_fraction(value):
    if isinstance(value, bool):
        problem("INPUT_ERROR", "booleans are not numeric inputs")
    if isinstance(value, float):
        if not isfinite(value):
            problem("INPUT_ERROR", "nonfinite binary64 input")
        return Fraction.from_float(value)
    if isinstance(value, (str, Decimal, int, Fraction)):
        try:
            if isinstance(value, Fraction):
                if (
                    value.numerator.bit_length() + value.denominator.bit_length()
                    > 10_000
                ):
                    problem("INPUT_ERROR", "rational input exceeds resource limit")
                return value
            if isinstance(value, str) and len(value) > 600:
                problem("INPUT_ERROR", "decimal  literal too long")
            if isinstance(value, int) and value.bit_length() > 4000:
                problem("INPUT_ERROR", "integer input exceeds resource limit")
            decimal = Decimal(value)
            if not decimal.is_finite():
                raise ValueError("expected finite decimal")
            digits = decimal.as_tuple()
            if len(digits.digits) > 512 or abs(digits.exponent) > 2000:
                raise ValueError("decimal exceeds input precision or exponent limit")
            return Fraction(decimal)
        except (ValueError, ArithmeticError) as exc:
            problem("INPUT_ERROR", str(exc))
    problem("INPUT_ERROR", f"unsupported numeric type {type(value).__name__}")


def timestamp(value):
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if isinstance(value, date) and not isinstance(value, datetime):
            value = datetime.combine(value, time.min)
        if isinstance(value, datetime):
            # A timezone-free Excel timestamp is defined by this interface as UTC.
            return (
                value.replace(tzinfo=timezone.utc)
                if value.tzinfo is None
                else value.astimezone(timezone.utc)
            )
    except (ValueError, OverflowError):
        pass
    problem("INPUT_ERROR", "expected ISO date or timestamp")


def as_list(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value) if isinstance(value, (tuple, list)) else value


def prepare(columns, dates, available_at, decision_at, uncertainty, max_cells):
    if not isinstance(columns, Mapping) or not isinstance(available_at, Mapping):
        problem("INPUT_ERROR", "columns and available_at must be mappings")
    if not isinstance(dates, (list, tuple)) or not dates:
        problem("INPUT_ERROR", "a nonempty date axis is required")
    if len(dates) > max_cells or len(columns) > max_cells:
        problem("INPUT_ERROR", "input dimensions exceed resource limit")
    days = [timestamp(v).date() for v in dates]
    if any(a >= b for a, b in zip(days, days[1:])):
        problem("INPUT_ERROR", "dates must be strictly increasing")
    deadlines = [None] * len(days)
    if decision_at is not None:
        if isinstance(decision_at, (list, tuple)):
            if len(decision_at) != len(days):
                problem("INPUT_ERROR", "decision timestamps must match dates")
            deadlines = [timestamp(v) for v in decision_at]
        else:
            deadlines = [timestamp(decision_at)] * len(days)
    if not isinstance(uncertainty, Mapping) or set(uncertainty) - set(columns):
        problem("INPUT_ERROR", "uncertainty must be a mapping over input columns")
    ref, carriers, original = {}, {}, {}
    width, cells = None, 0

    def capture(value, time_value, radius, depth=0):
        nonlocal cells
        value, time_value = as_list(value), as_list(time_value)
        if isinstance(value, list):
            if (
                depth >= 2
                or not isinstance(time_value, list)
                or len(value) != len(time_value)
            ):
                problem("INPUT_ERROR", "value and availability shapes must match")
            if len(value) > max_cells:
                problem("INPUT_ERROR", "input vector exceeds resource limit")
            converted = [
                capture(a, b, radius, depth + 1) for a, b in zip(value, time_value)
            ]
            return tuple([c[i] for c in converted] for i in range(3))
        cells += 1
        if cells > max_cells:
            problem("INPUT_ERROR", "input cell budget exceeded")
        when = timestamp(time_value)
        if value is None:
            return (
                Cell(
                    ready=when, state="INPUT_MISSING", reason="explicitly missing input"
                ),
                None,
                None,
            )
        exact = decimal_fraction(value)
        try:
            binary = float(exact)
        except OverflowError:
            problem("INPUT_ERROR", "input overflows binary64")
        if not isfinite(binary):
            problem("INPUT_ERROR", "input overflows binary64")
        text = value.hex() if isinstance(value, float) else str(value)
        return Cell(Interval(exact - radius, exact + radius), when), binary, text

    for name, raw in columns.items():
        if (
            not isinstance(name, str)
            or not name
            or name in {"__proto__", "constructor", "prototype"}
        ):
            problem("INPUT_ERROR", "invalid column name")
        if name not in available_at:
            problem("INPUT_ERROR", f"availability is required for {name}")
        value = as_list(raw)
        if isinstance(value, list):
            if len(value) != len(days):
                problem("INPUT_ERROR", f"{name} length does not match dates")
            matrix = [isinstance(as_list(row), list) for row in value]
            if any(matrix):
                if not all(matrix):
                    problem("INPUT_ERROR", f"{name} mixes panel and vector rows")
                n = len(value[0])
                if (
                    n == 0
                    or any(len(row) != n for row in value)
                    or (width is not None and n != width)
                ):
                    problem("INPUT_ERROR", f"{name} panel dimensions do not align")
                width = n
        radius = decimal_fraction(uncertainty.get(name, 0))
        if radius < 0:
            problem("INPUT_ERROR", "input uncertainty must be nonnegative")
        ref[name], carriers[name], original[name] = capture(
            value, available_at[name], radius
        )
    return days, deadlines, ref, carriers, original, width or 1


def stress_columns(columns, absolute, relative):
    def widen(node):
        if isinstance(node, list):
            return [widen(c) for c in node]
        if node.bound is None:
            return node
        lo, hi = node.bound.lower, node.bound.upper
        radius = absolute + relative * max(abs(lo), abs(hi))
        return Cell(Interval(lo - radius, hi + radius), node.ready)

    return {name: widen(data) for name, data in columns.items()}
