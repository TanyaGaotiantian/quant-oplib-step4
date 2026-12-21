"""Enclosures for the normal distribution and the leading principal component."""

from fractions import Fraction
from functools import lru_cache
from math import floor

import numpy as np

from .certification_reference import (
    ONE,
    ZERO,
    P,
    absolute,
    avg,
    compact,
    correlation,
    div,
    problem,
    sqrt,
    total,
    variance,
)
from .precision_controls import Interval, bisect_increasing, orient_principal_loading


def alternating_atan(q, digits):
    bound = Fraction(1, 10 ** (digits + 6))
    result = Fraction(0)
    power = Fraction(1, q)
    sign = 1
    k = 0
    while power / (2 * k + 1) > bound:
        result += sign * power / (2 * k + 1)
        power /= q * q
        sign = -sign
        k += 1
    next_term = sign * power / (2 * k + 1)
    return Interval(min(result, result + next_term), max(result, result + next_term))


@lru_cache(maxsize=16)
def pi_enclosure(digits):
    return P(16) * alternating_atan(5, digits) - P(4) * alternating_atan(239, digits)


@lru_cache(maxsize=16)
def gaussian_scale(digits):
    return ONE / sqrt(P(2) * pi_enclosure(digits), digits + 6)


def trigonometric(op, angle, digits):
    # Subtract any integer number of exact periods, using an interval for pi.
    # The sine and cosine are both 1-Lipschitz on the real line.
    period = P(2) * pi_enclosure(digits + 8)
    midpoint = (angle.lower + angle.upper) / 2
    period_mid = (period.lower + period.upper) / 2
    turns = floor(midpoint / period_mid + Fraction(1, 2))
    reduced = angle - P(turns) * period
    middle = (reduced.lower + reduced.upper) / 2
    radius = (reduced.upper - reduced.lower) / 2
    mag = abs(middle)
    if radius >= 2 or mag > 4:
        return Interval(-1, 1)
    degree = 1 if op == "sin" else 0
    term = P(mag if degree else 1)
    result = term
    sign = 1
    for _ in range(digits * 2 + 60):
        ratio = P(mag**2 / ((degree + 1) * (degree + 2)))
        following = compact(term * ratio, digits + 10)
        if ratio.upper <= 1 and following.upper <= Fraction(1, 10 ** (digits + 3)):
            rem = (
                Interval(-following.upper, 0)
                if sign == 1
                else Interval(0, following.upper)
            )
            bounded = result + rem
            break
        result = compact(
            result - following if sign == 1 else result + following, digits + 10
        )
        term = following
        degree += 2
        sign = -sign
    else:
        problem("UNVERIFIED", "trigonometric series remainder budget exhausted")
    if op == "sin" and middle < 0:
        bounded = ZERO - bounded
    return Interval(max(-1, bounded.lower - radius), min(1, bounded.upper + radius))


def cdf_point(g, x):
    key = (x, g.digits)
    if key in g.normal_cache:
        return g.normal_cache[key]
    g.spend()
    half = P("0.5")
    mag = abs(x)
    digits = g.digits
    target = Fraction(1, 10 ** (digits + 5))
    if not mag:
        return half
    if mag >= 100:
        tail = Interval(0, Fraction(1, 10**1500))
    elif mag <= 10:
        # Integrate the Taylor series of exp(-t²/2). After the terms
        # decrease, the next alternating term bounds the remainder.
        term = P(mag)
        total_ = term
        index = 0
        sign = 1
        while True:
            g.spend()
            ratio = P(
                Fraction(mag**2 * (2 * index + 1), 2 * (index + 1) * (2 * index + 3))
            )
            following = compact(term * ratio, digits + 10)
            if following.upper <= target and ratio.upper <= 1:
                remainder = (
                    Interval(-following.upper, 0)
                    if sign == 1
                    else Interval(0, following.upper)
                )
                integral = total_ + remainder
                break
            total_ = compact(
                total_ - following if sign == 1 else total_ + following, digits + 10
            )
            index += 1
            term = following
            sign = -sign
            if index > digits * 4 + 300:
                problem("UNVERIFIED", "normal series exhausted the remainder budget")
        tail = half - gaussian_scale(digits) * integral
    else:
        # Repeated integration by parts of the Gaussian tail gives alternating
        # upper/lower bounds. Stop at the smallest useful remainder.
        term = P(ONE.lower / mag)
        initial = term.upper
        series = term
        index = 0
        sign = 1
        while True:
            g.spend()
            nxt = compact(term * P(Fraction(2 * index + 1, mag**2)), digits + 10)
            if nxt.upper >= term.upper or nxt.upper <= target * initial:
                remainder = (
                    Interval(-nxt.upper, 0) if sign == 1 else Interval(0, nxt.upper)
                )
                series = series + remainder
                break
            series = compact(series - nxt if sign == 1 else series + nxt, digits + 10)
            term = nxt
            index += 1
            sign = -sign
            if index > digits * 4 + 300:
                problem("UNVERIFIED", "normal tail exhausted the remainder budget")
        tail = gaussian_scale(digits) * P(-mag * mag / 2).exp(digits + 6) * series
    tail = Interval(max(0, tail.lower), min(Fraction(1, 2), tail.upper))
    result = tail if x < 0 else ONE - tail
    if len(g.normal_cache) < 2000:
        g.normal_cache[key] = result
    return result


def normal_value(g, op, value):
    if op == "norm_cdf":
        return Interval(
            cdf_point(g, value.lower).lower, cdf_point(g, value.upper).upper
        )
    if value.lower <= 0 or value.upper >= 1:
        wholly_outside = value.upper <= 0 or value.lower >= 1
        problem(
            "DOMAIN_ERROR" if wholly_outside else "DOMAIN_UNCERTAIN",
            "probit requires 0 < p < 1",
        )
    width = Fraction(1, 10 ** min(40, (g.digits - 8) // 2))
    bracket = Interval(-100, 100)

    # Compute lower and upper inverse images independently for noisy inputs.
    def invert(p):
        if p == Fraction(1, 2):
            return ZERO
        if p not in g.normal_inverse_cache:
            enclosure = bisect_increasing(
                lambda x: cdf_point(g, x), P(p), bracket, width=width, max_steps=180
            )
            if len(g.normal_inverse_cache) >= 2000:
                return enclosure
            g.normal_inverse_cache[p] = enclosure
        return g.normal_inverse_cache[p]

    low = invert(value.lower)
    high = low if value.lower == value.upper else invert(value.upper)
    return Interval(low.lower, high.upper)


def principal_score(g, vectors):
    k = len(vectors)
    g.spend(k**3)
    last = [div(v[-1] - avg(v), sqrt(variance(v, 1), g.digits)) for v in vectors]
    cov = [
        [
            ONE if i == j else correlation(vectors[i], vectors[j], g.digits)
            for j in range(k)
        ]
        for i in range(k)
    ]
    if k == 2:
        rho = cov[0][1]
        if rho.lower <= 0 <= rho.upper:
            problem("NUMERIC_INSTABILITY", "the leading component is not separated")
        coeff = div(ONE, sqrt(P(2), g.digits))
        return coeff * (last[0] + last[1] if rho.lower > 0 else last[0] - last[1])

    if k > 16:
        problem("UNVERIFIED", "PCA reference is bounded to sixteen variables")
    center = np.array([[float((v.lower + v.upper) / 2) for v in row] for row in cov])
    try:
        _, vectors0 = np.linalg.eigh(center)
    except np.linalg.LinAlgError as exc:
        problem("NUMERIC_INSTABILITY", str(exc))
    v = vectors0[:, -1]
    if v[0] < 0:
        v = -v
    # Stereographic projection gives an exactly unit rational vector close
    # to the independent eigensolver proposal.
    u = [Fraction.from_float(float(r / (1 + v[0]))) for r in v[1:]]
    uu = sum(r * r for r in u)
    q = [(1 - uu) / (1 + uu), *[2 * r / (1 + uu) for r in u]]
    z = [int(i == 0) - q[i] for i in range(k)]
    zz = sum(r * r for r in z)
    Q = [
        [P(int(i == j) - (2 * z[i] * z[j] / zz if zz else 0)) for j in range(k)]
        for i in range(k)
    ]
    cols = list(zip(*Q))
    cq = [[total(a * b for a, b in zip(row, col)) for col in cols] for row in cov]
    cq_cols = list(zip(*cq))
    B = [[total(a * b for a, b in zip(col, vcol)) for vcol in cq_cols] for col in cols]
    beta = max(
        B[i][i].upper + sum(absolute(B[i][j]).upper for j in range(1, k) if j != i)
        for i in range(1, k)
    )
    gap = B[0][0].lower - beta
    if gap <= 0:
        problem("NUMERIC_INSTABILITY", "no certified leading eigengap")
    # By interlacing beta bounds lambda_2.  In the eigenbasis of C,
    # ||r||/(rho-beta) bounds sin(angle(q,v_1)); factor 2 bounds vector distance.
    radius = 2 * sum(absolute(B[i][0]).upper for i in range(1, k)) / gap
    if radius >= 1:
        problem("NUMERIC_INSTABILITY", "leading eigenvector residual is too large")
    lam_hi = max(
        B[i][i].upper + sum(absolute(B[i][j]).upper for j in range(k) if j != i)
        for i in range(k)
    )
    try:
        loading = orient_principal_loading(
            Interval(B[0][0].lower, lam_hi),
            [Interval(0, max(0, beta))],
            [Interval(x - radius, x + radius) for x in q],
        )
    except ValueError as exc:
        problem("NUMERIC_INSTABILITY", str(exc))
    return total(a * b for a, b in zip(loading, last))
