"""Statistical reference reductions over explicit time or asset windows."""

from fractions import Fraction
from math import floor

from .certification_reference import (
    ONE,
    ZERO,
    P,
    absolute,
    avg,
    coincident_ranks,
    correlation,
    div,
    extreme,
    less,
    nonzero,
    problem,
    sqrt,
    square,
    total,
)


def order(xs):
    ranks = coincident_ranks(xs)
    return [x for _, x in sorted(zip(ranks, xs), key=lambda pair: pair[0].lower)]


def quantile(xs, p):
    if not 0 <= p <= 1 or not xs:
        problem("INPUT_ERROR", "quantile probability or series is invalid")
    ordered = order(xs)
    i, frac = divmod((len(xs) - 1) * p, 1)
    return ordered[i] * P(1 - frac) + ordered[min(i + 1, len(xs) - 1)] * P(frac)


def mad(xs):
    center = quantile(xs, Fraction(1, 2))
    return center, quantile([absolute(v - center) for v in xs], Fraction(1, 2))


def clip(y, lo, hi):
    return extreme([extreme([y, lo], True), hi], False)


def winsorize(op, xs, params):
    if "mad" in op:
        k = params[0]
        if k <= 0:
            problem("INPUT_ERROR", "MAD multiplier must be positive")
        med, dev = mad(xs)
        width = P(k) * P("1.4826") * dev
        return med - width, med + width
    p, q = params
    if not 0 <= p <= q <= 1:
        problem("INPUT_ERROR", "winsorization quantiles must be ordered in [0,1]")
    return quantile(xs, p), quantile(xs, q)


def regression(ys, xs, constant_allowed):
    mx, my = avg(xs), avg(ys)
    x = [v - mx for v in xs]
    y = [v - my for v in ys]
    xx = total(map(square, x))
    if xx == ZERO and constant_allowed:
        slope = ZERO
    else:
        slope = div(total(a * b for a, b in zip(x, y)), xx)
    fitted = [my + slope * v for v in x]
    return slope, my - slope * mx, fitted


def additional_window(g, op, vectors, params):
    xs = vectors[0]
    last = xs[-1]
    n = len(xs)
    d = g.digits
    if op in {"ts_mad", "ts_robust_z"}:
        med, dev = mad(xs)
        return dev if op == "ts_mad" else div(last - med, P("1.4826") * dev)
    if op == "ts_mean_abs_dev":
        mean = avg(xs)
        return avg([absolute(x - mean) for x in xs])
    if op == "ts_drawdown":
        return div(last, extreme(xs, True)) - ONE
    if op == "ts_max_drawdown":
        if any(x.lower <= 0 for x in xs):
            problem(
                "DOMAIN_ERROR" if any(x.upper <= 0 for x in xs) else "DOMAIN_UNCERTAIN",
                "drawdown requires positive levels",
            )
        peak = xs[0]
        worst = ZERO
        for x in xs:
            peak = extreme([peak, x], True)
            worst = extreme([worst, div(x, peak) - ONE], False)
        return worst
    if op in {
        "ts_slope",
        "ts_r2",
        "ts_slope_pct",
        "ts_trend",
        "ts_cycle",
        "ts_residual",
    }:
        slope, _, fitted = regression(xs, [P(i) for i in range(n)], False)
        if op == "ts_slope":
            return slope
        if op == "ts_slope_pct":
            return div(slope * P(n - 1), avg(xs))
        if op == "ts_trend":
            return fitted[-1]
        if op == "ts_r2":
            mean = avg(xs)
            sst = total(square(y - mean) for y in xs)
            return (
                ZERO
                if sst == ZERO
                else ONE - div(total(square(y - b) for y, b in zip(xs, fitted)), sst)
            )
        return last - fitted[-1]
    if op == "wma":
        return total(P(i) * x for i, x in enumerate(xs, 1)) / P(
            Fraction(n * (n + 1), 2)
        )
    if op == "ts_lowpass":
        return avg(xs)
    if op == "ts_highpass":
        return last - avg(xs)
    if op == "ts_autocorr":
        lag = params[0]
        if lag.denominator != 1 or not 1 <= lag < n - 1:
            problem(
                "DOMAIN_ERROR", "autocorrelation requires at least two lagged pairs"
            )
        j = int(lag)
        return correlation(xs[j:], xs[:-j], d)
    if op == "rolling_cov":
        ys = vectors[1]
        ddof = params[0] if params else 1
        if ddof not in {0, 1}:
            problem("INPUT_ERROR", "invalid covariance degrees of freedom")
        if n <= ddof:
            problem("DOMAIN_ERROR", "covariance needs more observations than ddof")
        mx, my = avg(xs), avg(ys)
        return total((x - mx) * (y - my) for x, y in zip(xs, ys)) / P(n - ddof)
    if op in {"rolling_beta", "rolling_alpha", "rolling_resid", "orthogonality_resid"}:
        slope, intercept, fitted = regression(
            xs, vectors[1], op != "orthogonality_resid"
        )
        return (
            slope
            if op == "rolling_beta"
            else intercept
            if op == "rolling_alpha"
            else last - fitted[-1]
        )
    if op == "conditional_corr":
        v = [(a, b) for a, b, c in zip(*vectors) if less(ZERO, c)]
        if len(v) < 2:
            problem("DOMAIN_ERROR", "conditional correlation needs two selected pairs")
        return correlation(*zip(*v), d)
    if op in {"ts_cvar", "ts_hist_var", "ts_var", "ts_tail_contrib"}:
        q = params[0]
        if not 0 < q <= 1 or (op == "ts_tail_contrib" and q == 1):
            problem("INPUT_ERROR", "tail fraction outside its domain")
        if op in {"ts_hist_var", "ts_var"}:
            return quantile(xs, q)
        k = max(1, floor(n * q))
        if op == "ts_cvar":
            return avg(order(xs)[:k])
        mag = list(map(absolute, xs))
        return div(total(order(mag)[-k:]), total(mag))
    if op in {"ts_upside_std", "ts_downside_std"}:
        terms = [square(extreme([x, ZERO], op == "ts_upside_std")) for x in xs]
        return sqrt(avg(terms), d)
    if op in {"ts_mean_if", "ts_sum_if"}:
        selection = [x for x, c in zip(*vectors) if nonzero(c)]
        if op == "ts_mean_if" and not selection:
            problem("DOMAIN_ERROR", "no records meet the condition")
        return avg(selection) if op == "ts_mean_if" else total(selection)
    if op == "ts_count_if":
        return P(sum(map(nonzero, xs)))
    if op == "ts_bin":
        (k,) = params
        if k.denominator != 1 or not 2 <= k <= 4096:
            problem(
                "UNVERIFIED", "bin reference supports integer bin counts from 2 to 4096"
            )
        g.spend(n * int(k))
        return P(
            sum(less(quantile(xs, Fraction(j, k)), last) for j in range(1, int(k)))
        )
    if op in {"winsorize_ts", "winsorize_mad_ts"}:
        return clip(last, *winsorize(op, xs, params))
    problem("UNVERIFIED", f"no window reference for {op}")
