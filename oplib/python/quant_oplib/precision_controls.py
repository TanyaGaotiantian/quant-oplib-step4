"""Numerical precision control primitives for the Step-4 certification layer.

Implements the interval/error-budget/status rules described in the numerical
precision certification design report.  Candidate values come from the Node /
mathjs-compatible evaluation path; reference values are computed independently
in Python with exact Fractions and mpmath high-precision intervals.
"""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction
import math
import mpmath as mp

mp.mp.dps = 80
getcontext().prec = 80

STATUS_PASS = "PASS"
STATUS_PRECISION_FAIL = "PRECISION_FAIL"
STATUS_UNVERIFIED = "UNVERIFIED"
STATUS_DOMAIN_ERROR = "DOMAIN_ERROR"
STATUS_DOMAIN_UNCERTAIN = "DOMAIN_UNCERTAIN"
STATUS_THRESHOLD_FLIP = "THRESHOLD_FLIP"
STATUS_THRESHOLD_UNCERTAIN = "THRESHOLD_UNCERTAIN"
STATUS_LOOKAHEAD_ERROR = "LOOKAHEAD_ERROR"
STATUS_INPUT_ERROR = "INPUT_ERROR"


def exact_fraction(value) -> Fraction:
    """Preserve a decimal input literal as an exact rational number."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        # The candidate engine receives binary64; exact decimal text is preferred.
        return Fraction(Decimal(str(value)))
    return Fraction(Decimal(str(value).strip()))


def mp_interval_from_fraction(x: Fraction):
    """High-precision mpmath interval enclosing exact rational x."""
    center = mp.mpf(x.numerator) / mp.mpf(x.denominator)
    # mp.mpf division is rounded to 80 dps; enlarge by a tiny directed margin.
    eps = mp.mpf("1e-70") * max(1, abs(center))
    return mp.iv.mpf([center - eps, center + eps])


@dataclass(frozen=True)
class Interval:
    """Closed interval [lo, hi] with exact Fraction endpoints for rational steps."""
    lo: Fraction
    hi: Fraction

    @classmethod
    def point(cls, value) -> "Interval":
        f = exact_fraction(value)
        return cls(f, f)

    @classmethod
    def from_values(cls, lo, hi) -> "Interval":
        return cls(exact_fraction(lo), exact_fraction(hi))

    @property
    def width(self) -> Fraction:
        return self.hi - self.lo

    def add(self, other: "Interval") -> "Interval":
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: "Interval") -> "Interval":
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def mul(self, other: "Interval") -> "Interval":
        vals = [self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi]
        return Interval(min(vals), max(vals))

    def div(self, other: "Interval") -> "Interval":
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("division interval contains zero")
        vals = [self.lo / other.lo, self.lo / other.hi, self.hi / other.lo, self.hi / other.hi]
        return Interval(min(vals), max(vals))

    def transpose(self) -> "Interval":
        return Interval(self.hi, self.lo)


def interval_from_mp(iv):
    """Convert mpmath interval to our display/audit structure (as Decimal strings)."""
    a, b = iv._mpi_[0], iv._mpi_[1] if hasattr(iv, "_mpi_") else (iv.a, iv.b)
    return a, b


def mp_ref_point(value) -> mp.mpf:
    f = exact_fraction(value)
    return mp.mpf(f.numerator) / mp.mpf(f.denominator)


def ref_interval_math(op: str, args: list[Fraction]):
    """Independent high-precision reference for transcendental base operators.

    Returns (lo, hi) as mp.mpf endpoints; endpoints enclose the reference value
    at 80-digit working precision with a conservative outward margin.
    """
    xs = [mp_ref_point(a) for a in args]
    try:
        if op == "exp":
            v = mp.exp(xs[0])
        elif op in ("log", "ln"):
            if xs[0] <= 0:
                return None
            v = mp.log(xs[0])
        elif op == "log10":
            if xs[0] <= 0:
                return None
            v = mp.log10(xs[0])
        elif op == "log2":
            if xs[0] <= 0:
                return None
            v = mp.log(xs[0]) / mp.log(2)
        elif op == "log1p":
            if xs[0] <= -1:
                return None
            v = mp.log1p(xs[0])
        elif op == "sqrt":
            if xs[0] < 0:
                return None
            v = mp.sqrt(xs[0])
        elif op == "cbrt":
            v = mp.sign(xs[0]) * mp.power(abs(xs[0]), mp.mpf(1) / 3)
        elif op == "tanh":
            v = mp.tanh(xs[0])
        elif op == "sinh":
            v = mp.sinh(xs[0])
        elif op == "cosh":
            v = mp.cosh(xs[0])
        elif op == "sigmoid":
            e = mp.exp(-xs[0])
            v = 1 / (1 + e)
        elif op == "softplus":
            v = mp.log(1 + mp.exp(xs[0]))
        elif op == "pow":
            if xs[0] < 0 and not mp.almosteq(xs[1], mp.floor(xs[1])):
                return None
            v = mp.power(xs[0], xs[1])
        elif op == "sign_amplitude":
            v = mp.sign(xs[0]) * mp.power(abs(xs[0]), xs[1]) if xs[1] > 0 else None
            if v is None:
                return None
        else:
            return None
        # Conservative 80-digit interval envelope: 1e-60 relative margin.
        margin = mp.mpf("1e-60") * max(1, abs(v))
        return v - margin, v + margin
    except Exception:
        return None


def budget(y, atol=1e-12, rtol=1e-10):
    return atol + rtol * abs(float(y))


def error_against_point(candidate_float, reference_float, atol=1e-12, rtol=1e-10):
    """Return (status, abs_error, rel_error, budget)."""
    cand = float(candidate_float)
    ref = float(reference_float)
    if math.isnan(cand) or math.isnan(ref):
        return (STATUS_PASS if math.isnan(cand) and math.isnan(ref) else STATUS_PRECISION_FAIL), None, None, None
    ae = abs(cand - ref)
    re_ = ae / abs(ref) if ref != 0 else None
    b = budget(ref, atol, rtol)
    return (STATUS_PASS if ae <= b else STATUS_PRECISION_FAIL), ae, re_, b


def judge_interval(candidate, lo, hi, atol=1e-12, rtol=1e-10):
    """Conservative PASS/PRECISION_FAIL/UNVERIFIED decision for reference [lo,hi]."""
    cand = float(candidate)
    L = float(lo); U = float(hi)
    if math.isnan(cand):
        return STATUS_PRECISION_FAIL, None, None, None
    e_max = max(abs(cand - L), abs(cand - U))
    e_min = max(0.0, L - cand, cand - U)
    B_min = atol + rtol * max(0.0, L, -U)
    B_max = atol + rtol * max(abs(L), abs(U))
    if e_max <= B_min:
        return STATUS_PASS, e_max, e_min, B_max
    if e_min > B_max:
        return STATUS_PRECISION_FAIL, e_max, e_min, B_max
    return STATUS_UNVERIFIED, e_max, e_min, B_max


def threshold_decision(candidate, lo, hi, boundary):
    """Compare a threshold decision y > boundary against reference interval."""
    if lo > boundary:
        expected = 1
    elif hi <= boundary:
        expected = 0
    else:
        return STATUS_THRESHOLD_UNCERTAIN, None
    return (STATUS_PASS if int(candidate) == expected else STATUS_THRESHOLD_FLIP), expected


def domain_status(lo, hi, required: str):
    """Check interval domain (e.g. 'gt0' for log, 'ge0' for sqrt)."""
    if required == "gt0":
        if hi <= 0: return STATUS_DOMAIN_ERROR
        if lo <= 0: return STATUS_DOMAIN_UNCERTAIN
        return STATUS_PASS
    if required == "ge0":
        if hi < 0: return STATUS_DOMAIN_ERROR
        if lo < 0: return STATUS_DOMAIN_UNCERTAIN
        return STATUS_PASS
    return STATUS_PASS
