"""Independent interval operations and controls for numerical verification."""

from bisect import bisect_right
from calendar import monthrange
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal, DecimalException
from fractions import Fraction
from math import floor, isfinite


class PrecisionUnverified(ValueError):
    """The available bounds cannot justify the requested operation or decision."""


_observer = ContextVar("interval_observer", default=None)


@contextmanager
def observe_intervals(observer):
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)


def _record(op, inputs, result):
    observer = _observer.get()
    if observer is not None:
        observer(op, inputs, result)
    return result


@dataclass(frozen=True)
class Interval:
    lower: Fraction
    upper: Fraction

    def __post_init__(self):
        object.__setattr__(self, "lower", Fraction(self.lower))
        object.__setattr__(self, "upper", Fraction(self.upper))
        if self.lower > self.upper:
            raise ValueError("interval bounds are out of order")

    @classmethod
    def exact(cls, value):
        return cls(value, value)

    def __add__(self, other):
        return _record("+", (self, other), Interval(self.lower + other.lower, self.upper + other.upper))

    def __sub__(self, other):
        return _record("-", (self, other), Interval(self.lower - other.upper, self.upper - other.lower))

    def __mul__(self, other):
        ends = [
            a * b for a in (self.lower, self.upper) for b in (other.lower, other.upper)
        ]
        return _record("*", (self, other), Interval(min(ends), max(ends)))

    def __truediv__(self, other):
        if other.lower == other.upper == 0:
            raise ZeroDivisionError("denominator is zero")
        if other.lower <= 0 <= other.upper:
            raise PrecisionUnverified("denominator interval contains zero")
        reciprocal = (1 / other.upper, 1 / other.lower)
        ends = [x * y for x in (self.lower, self.upper) for y in reciprocal]
        return _record("/", (self, other), Interval(min(ends), max(ends)))

    def abs_bounds(self):
        closest = 0 if self.lower <= 0 <= self.upper else min(abs(self.lower), abs(self.upper))
        return closest, max(abs(self.lower), abs(self.upper))

    def sqrt(self, digits=64):
        if self.upper < 0:
            raise ValueError("square root requires a nonnegative argument")
        if self.lower < 0:
            raise PrecisionUnverified("square root interval crosses zero")
        return _record("sqrt", (self,), self._monotone_decimal("sqrt", digits))

    def ln(self, digits=64):
        if self.upper <= 0:
            raise ValueError("logarithm requires a positive argument")
        if self.lower <= 0:
            raise PrecisionUnverified("logarithm interval reaches zero")
        return _record("ln", (self,), self._monotone_decimal("ln", digits))

    def exp(self, digits=64):
        return _record("exp", (self,), self._monotone_decimal("exp", digits))

    def _monotone_decimal(self, method, digits):
        limits = {"prec": digits, "Emin": -9999, "Emax": 9999}
        nearest = Context(**limits)

        def endpoint(value, rounding, widen):
            if (method == "sqrt" and value == 0) or (method == "ln" and value == 1):
                return Fraction(0)
            if method == "exp" and value == 0:
                return Fraction(1)
            directed = Context(**limits, rounding=rounding)
            argument = directed.divide(Decimal(value.numerator), Decimal(value.denominator))
            if value != 0 and argument.is_zero():
                raise PrecisionUnverified("Decimal input underflow")
            rounded = getattr(nearest, method)(argument)
            # These Decimal functions are correctly rounded to nearest.
            return Fraction(widen(rounded))

        try:
            lo = endpoint(self.lower, ROUND_FLOOR, nearest.next_minus)
            hi = endpoint(self.upper, ROUND_CEILING, nearest.next_plus)
        except (DecimalException, OverflowError) as exc:
            raise PrecisionUnverified("Decimal range exceeded") from exc
        return Interval(max(0, lo) if method in ("sqrt", "exp") else lo, hi)


def error_check(candidate, reference, *, atol=Fraction("1e-12"), rtol=Fraction("1e-10")):
    """Compare a finite binary64 candidate with a reference enclosure."""
    if atol < 0 or rtol < 0:
        raise ValueError("error tolerances must be nonnegative")
    if candidate is None or not isfinite(candidate):
        return "PRECISION_FAIL", None, None
    # JSON may deserialize a Number as int. Recover its binary64 value.
    error_min, error_max = (reference - Interval.exact(float(candidate))).abs_bounds()
    ref_min, ref_max = reference.abs_bounds()
    if error_max <= atol + rtol * ref_min:
        return "PASS", error_min, error_max
    if error_min > atol + rtol * ref_max:
        return "PRECISION_FAIL", error_min, error_max
    return "UNVERIFIED", error_min, error_max


def strict_less(left, right):
    if left.upper < right.lower:
        return True
    if left.lower >= right.upper:
        return False
    raise PrecisionUnverified("strict comparison changes within the bounds")


def round_integer(value):
    """Round to a real integer with half ties toward positive infinity."""
    half = Fraction(1, 2)
    lo, hi = floor(value.lower + half), floor(value.upper + half)
    if lo != hi:
        raise PrecisionUnverified("rounding interval spans multiple integers")
    return lo


def average_ranks(values):
    """Ascending one-based ranks. Omit missing entries and tie only equal points."""
    ordered = sorted((v.lower, v.upper, i) for i, v in enumerate(values) if v is not None)
    ranks = [None] * len(values)
    end = 0
    while end < len(ordered):
        start = end
        lower, upper, _ = ordered[start]
        end += 1
        while lower == upper and end < len(ordered) and ordered[end][:2] == (lower, upper):
            end += 1
        if end < len(ordered) and upper >= ordered[end][0]:
            raise PrecisionUnverified("rank order or tie changes within the bounds")
        rank = Interval.exact(Fraction(start + 1 + end, 2))
        for _, _, index in ordered[start:end]:
            ranks[index] = rank
    return ranks


def trailing_window(end, width, *, offset=0):
    """Return indices up to row end or None for insufficient history."""
    if any(type(value) is not int for value in (end, width, offset)) or end < 0 or width < 1 or offset < 0:
        raise ValueError("require nonnegative integer row and offset, positive integer width")
    stop = end + 1 - offset
    return range(stop - width, stop) if stop >= width else None


def lagged_pairs(end, width, lag):
    """The row end is the publication cutoff for both series."""
    if type(lag) is not int:
        raise ValueError("lag must be an integer")
    if lag < 0:
        raise PrecisionUnverified("negative lag would read future observations")
    window = trailing_window(end, width)
    if window is None or window.start < lag:
        return None
    return [(i, i - lag) for i in window]


def calendar_lag_indices(dates, months):
    """Select the last observation at or before a month-end-preserving target."""
    if type(months) is not int or months < 1:
        raise ValueError("months must be a positive integer")
    if any(left >= right for left, right in zip(dates, dates[1:])):
        raise PrecisionUnverified("calendar index requires strictly increasing dates")
    indices = []
    for i, current in enumerate(dates):
        year, month = divmod(current.year * 12 + current.month - 1 - months, 12)
        if year < 1:
            indices.append(None)
            continue
        last_day = monthrange(year, month + 1)[1]
        at_month_end = current.day == monthrange(current.year, current.month)[1]
        target = date(year, month + 1, last_day if at_month_end else min(current.day, last_day))
        previous = bisect_right(dates, target, hi=i) - 1
        indices.append(previous if previous >= 0 else None)
    return indices


def seeded_average(values, width, alpha):
    """Use a fresh SMA seed for each contiguous run of observed values."""
    if type(width) is not int or width < 1 or not 0 < alpha.lower <= alpha.upper <= 1:
        raise ValueError("require positive width and 0 < alpha <= 1")
    output = [None] * len(values)
    one = Interval.exact(1)
    weight = one - alpha
    seed_sum = Interval.exact(0)
    count = 0
    state = None
    for i, value in enumerate(values):
        if value is None:
            seed_sum, count = Interval.exact(0), 0
            state = None
        elif state is not None:
            state = weight * state + alpha * value
            output[i] = state
        else:
            seed_sum = seed_sum + value
            count += 1
            if count == width:
                state = seed_sum / Interval.exact(width)
                output[i] = state
    return output


def bisect_increasing(evaluate, target, bracket, *, width, max_steps):
    """Enclose inverse values of a continuous strictly increasing function."""
    if width <= 0 or type(max_steps) is not int or max_steps < 0:
        raise ValueError("require positive width and nonnegative integer step limit")
    lo, hi = bracket.lower, bracket.upper
    if evaluate(lo).upper > target.lower or evaluate(hi).lower < target.upper:
        raise PrecisionUnverified("function bounds do not establish the root bracket")
    for _ in range(max_steps):
        if hi - lo <= width:
            break
        mid = (lo + hi) / 2
        image = evaluate(mid)
        if image == target and target.lower == target.upper:
            return Interval.exact(mid)
        if image.upper <= target.lower:
            lo = mid
        elif image.lower >= target.upper:
            hi = mid
        else:
            raise PrecisionUnverified("function bounds do not determine the bisection branch")
    if hi - lo > width:
        raise PrecisionUnverified("bisection exhausted its step limit")
    return Interval(lo, hi)


def _dot(left, right):
    return sum((a * b for a, b in zip(left, right, strict=True)), Interval.exact(0))


def linear_solution_bounds(matrix, rhs, center, preconditioner):
    """Bound a square system via R and the infinity norm of I - R A."""
    n = len(matrix)
    if not n or len(rhs) != n or len(center) != n or len(preconditioner) != n:
        raise ValueError("linear system dimensions differ")
    if any(len(r) != n for r in (*matrix, *preconditioner)):
        raise ValueError("linear system requires square matrices")
    columns = tuple(zip(*matrix, strict=True))
    r = [[Interval.exact(v) for v in row] for row in preconditioner]
    x = [Interval.exact(v) for v in center]
    # If q < 1, the inverse of R A exists with norm at most 1 / (1 - q).
    q = max(
        sum((Interval.exact(int(i == j)) - _dot(row, col)).abs_bounds()[1] for j, col in enumerate(columns))
        for i, row in enumerate(r)
    )
    if q >= 1:
        raise PrecisionUnverified("matrix inverse bound is inconclusive")
    residual = [b - _dot(row, x) for row, b in zip(matrix, rhs, strict=True)]
    correction = max(_dot(row, residual).abs_bounds()[1] for row in r) / (1 - q)
    return [Interval(v.lower - correction, v.upper + correction) for v in x]


def orient_principal_loading(dominant, others, loading):
    """Check isolation and fix sign after obtaining independent eigenpair bounds."""
    if not others or not loading:
        raise ValueError("require another eigenvalue and at least one loading")
    if dominant.lower <= 0 or any(value.upper >= dominant.lower for value in others):
        raise PrecisionUnverified("dominant eigenvalue is not isolated")
    zero = Interval.exact(0)
    total = sum(loading, zero)
    if total != zero and total.lower <= 0 <= total.upper:
        raise PrecisionUnverified("orientation may depend on the zero-sum tie rule")
    sign_reference = loading[0] if total == zero else total
    if sign_reference.lower < 0 <= sign_reference.upper:
        raise PrecisionUnverified("orientation can change sign")
    if sign_reference.upper < 0:
        return [zero - value for value in loading]
    return list(loading)
