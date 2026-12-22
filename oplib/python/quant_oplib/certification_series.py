"""Window, recurrence, matrix and technical reference kernels."""

from fractions import Fraction
from math import floor

import numpy as np

from .certification_reference import (
    DIRECTIONS,
    DISCRETE,
    LAGS,
    LEAD,
    MISSING,
    ONE,
    SMOOTH,
    WINDOW,
    ZERO,
    Cell,
    P,
    ReferenceIssue,
    absolute,
    attempt,
    avg,
    coincident_ranks,
    compact,
    correlation,
    div,
    equal,
    extreme,
    latest,
    less,
    parameter,
    point,
    powers,
    problem,
    sqrt,
    square,
    total,
    values_of,
    variance,
)
from .certification_statistics import (
    additional_window,
    clip,
    order,
    quantile,
    regression,
    winsorize,
)
from .precision_controls import (
    PrecisionUnverified,
    calendar_lag_indices,
    linear_solution_bounds,
)

WAIT = Cell(state="WARMUP", reason="insufficient history")


def is_missing(cell):
    return cell.state in MISSING


def sign(x):
    return int(less(ZERO, x)) - int(less(x, ZERO))


def window_value(g, op, vectors, params):
    xs = vectors[0]
    n = len(xs)
    a = xs[-1]
    if op in {"sma", "ts_mean"}:
        return avg(xs)
    if op == "ts_sum":
        return total(xs)
    if op in {
        "ts_min",
        "ts_max",
        "ts_range",
        "ts_range_position",
        "ts_dist_high_pct",
        "ts_dist_low_pct",
        "ts_minmax",
    }:
        lo, hi = extreme(xs, False), extreme(xs, True)
        if op == "ts_min":
            return lo
        if op == "ts_max":
            return hi
        if op == "ts_range":
            return hi - lo
        if op in {"ts_range_position", "ts_minmax"}:
            return P("0.5") if equal(hi, lo) else div(a - lo, hi - lo)
        return div(a, hi if op == "ts_dist_high_pct" else lo) - ONE
    if op in {
        "ts_rank",
        "ts_percentile",
        "ts_median",
        "ts_quantile",
        "rolling_rank_corr",
        "ts_time_since_high",
        "ts_time_since_low",
        "ts_normal_score",
    }:
        ranks = coincident_ranks(xs)
        if op in {"ts_rank", "ts_percentile"}:
            return (ranks[-1] - P("0.5")) / P(n)
        if op == "ts_normal_score":
            from .certification_special import normal_value

            return normal_value(g, "probit", (ranks[-1] - P("0.5")) / P(n))
        if op == "rolling_rank_corr":
            return correlation(ranks, coincident_ranks(vectors[1]), g.digits)
        if op in {"ts_time_since_high", "ts_time_since_low"}:
            fn = max if op == "ts_time_since_high" else min
            edge = fn(r.lower for r in ranks)
            return P(n - 1 - next(i for i, r in enumerate(ranks) if r.lower == edge))
        q = params[0] if op == "ts_quantile" else Fraction(1, 2)
        if not 0 <= q <= 1:
            problem("INPUT_ERROR", "quantile p must be in [0,1]")
        ordered = [x for _, x in sorted(zip(ranks, xs), key=lambda pair: pair[0].lower)]
        j, rem = divmod((n - 1) * q, 1)
        return ordered[j] * (ONE - P(rem)) + ordered[min(j + 1, n - 1)] * P(rem)
    if op in {"rolling_corr", "price_volume_corr", "price_oi_corr"}:
        return correlation(xs, vectors[1], g.digits)
    if op == "ts_win_rate":
        return P(sum(less(ZERO, x) for x in xs)) / P(n)
    if op not in {
        "ts_demean",
        "ts_deviation",
        "ts_deviation_pct",
        "ts_variance",
        "ts_std",
        "ts_zscore",
        "ts_cv",
        "ts_jump_fraction",
        "ts_skew",
        "ts_kurt",
    }:
        return additional_window(g, op, vectors, params)
    mean = avg(xs)
    if op in {"ts_demean", "ts_deviation"}:
        return a - mean
    if op == "ts_deviation_pct":
        return div(a, mean) - ONE
    ddof = params[0] if op in {"ts_variance", "ts_std"} and params else 1
    if ddof not in {0, 1} or n <= ddof:
        problem("INPUT_ERROR", "invalid degrees of freedom")
    var = variance(xs, ddof)
    if op == "ts_variance":
        return var
    sd = sqrt(var, g.digits)
    if op == "ts_std":
        return sd
    if op == "ts_zscore":
        return div(a - mean, sd)
    if op == "ts_cv":
        return div(sd, absolute(mean))
    if op == "ts_jump_fraction":
        z = params[0]
        if z < 0:
            problem("INPUT_ERROR", "jump threshold must be nonnegative")
        return P(
            sum(
                not equal(x, mean)
                if sd == ZERO
                else less(P(z) * sd, absolute(x - mean))
                for x in xs
            )
        ) / P(n)
    dev = [x - mean for x in xs]
    m2 = avg(list(map(square, dev)))
    if op == "ts_skew":
        return (
            sqrt(P(n * (n - 1)), g.digits)
            / P(n - 2)
            * div(avg([x * square(x) for x in dev]), m2 * sqrt(m2, g.digits))
        )
    if op == "ts_kurt":
        g2 = div(avg([square(square(x)) for x in dev]), square(m2)) - P(3)
        return P(Fraction(n - 1, (n - 2) * (n - 3))) * (P(n + 1) * g2 + P(6))
    problem("UNVERIFIED", f"missing window kernel for {op}")


def each_window(g, inputs, width, fn, *, offset=0, discrete=False):
    out = [WAIT] * g.length
    for t in range(width - 1 + offset, g.length):
        g.spend(len(inputs) * width)
        win = [x[t + 1 - offset - width : t + 1 - offset] for x in inputs]
        flat = [c for row in win for c in row]
        out[t] = g.cell(
            flat,
            lambda xs: fn(
                [xs[i * width : (i + 1) * width] for i in range(len(inputs))]
            ),
            discrete,
        )
    return out


def smoother(g, values, width, alpha):
    out = [WAIT] * g.length
    seed = []
    state = None
    reset = Cell(ZERO)
    warmup = WAIT
    for i, x in enumerate(values):
        if x.bound is None:
            if is_missing(x):
                out[i] = x
                reset = Cell(ZERO, x.ready)
                warmup = Cell(ready=x.ready, state=WAIT.state, reason=WAIT.reason)
                seed.clear()
                state = None
            else:
                deps = [x, reset, *seed] if state is None else [x, state]
                state = g.cell(deps, avg)
                out[i] = state
        elif state is None:
            seed.append(x)
            if len(seed) == width:
                state = g.cell([*seed, reset], lambda v: avg(v[:-1]))
                out[i] = state
                seed.clear()
            else:
                warmup = Cell(ready=latest([warmup, x]), state=WAIT.state, reason=WAIT.reason)
                out[i] = warmup
        else:
            state = g.cell([state, x], lambda v: (ONE - alpha) * v[0] + alpha * v[1])
            out[i] = state
    return out


def pairwise(g, a, b, fn, discrete=False):
    return [g.cell([x, y], lambda v: fn(*v), discrete) for x, y in zip(a, b)]


def lagged(g, op, x, params):
    calendar = op.startswith("cal_")
    if op == "cal_yoy" and params != [12]:
        problem("INPUT_ERROR", "cal_yoy requires 12 months")
    if calendar:
        n = params[0]
        if n < 1 or n.denominator != 1:
            problem("INPUT_ERROR", "calendar lag requires positive integer months")
        indices = calendar_lag_indices(g.dates, int(n))
    else:
        n = params[0] if params else 12 if op in {"yoy", "yoy_of_yoy"} else 1
        if Fraction(n).denominator != 1:
            problem("INPUT_ERROR", "lag must be an integer")
        n = int(n)
        if n < (0 if op in {"delay", "diff", "diff2"} else 1):
            problem("INPUT_ERROR", "lag outside domain")
        indices = [i - n if i >= n else None for i in range(g.length)]

    def apply(data, ratio=False):
        out = [WAIT] * g.length
        for i, j in enumerate(indices):
            if j is not None:
                out[i] = g.cell(
                    [data[i], data[j]],
                    lambda v: div(*v) - ONE if ratio else v[0] - v[1],
                )
        return out

    if op in {"delay", "cal_lag"}:
        return [WAIT if j is None else x[j] for j in indices]
    if op == "cagr":
        ppy = params[1] if len(params) > 1 else 252
        if n < 2 or ppy <= 0:
            problem(
                "INPUT_ERROR", "CAGR requires window >=2 and positive annualization"
            )
        out = [WAIT] * g.length

        def annualize(v):
            if any(a.lower <= 0 for a in v):
                problem(
                    "DOMAIN_ERROR"
                    if any(a.upper <= 0 for a in v)
                    else "DOMAIN_UNCERTAIN",
                    "CAGR requires positive endpoints",
                )
            return powers(div(*v), P(Fraction(ppy, n)), g.digits) - ONE

        for i, j in enumerate(indices):
            if j is not None:
                out[i] = g.cell([x[i], x[j]], annualize)
        return out
    if op == "mom_accel":
        change = apply(x, True)
        out = [WAIT] * g.length
        for i, j in enumerate(indices):
            if j is not None:
                out[i] = g.cell([change[i], change[j]], lambda v: v[0] - v[1])
        return out
    if op == "diff2":
        return apply(apply(x))
    if op == "yoy_of_yoy":
        return apply(apply(x, True), True)
    return apply(x, op not in {"diff", "cal_diff", "oi_change"})


def directions(g, op, x, w):
    def ratio(seq):
        signs = [sign(seq[i + 1] - seq[i]) for i in range(w)]
        nz = [s for s in signs if s]
        if op == "ts_direction_consistency":
            if len(nz) < 2:
                problem("DOMAIN_ERROR", "no consecutive nonzero differences")
            return P(Fraction(sum(a == b for a, b in zip(nz, nz[1:])), len(nz) - 1))
        out = P(Fraction(nz.count(1), len(nz)) if nz else Fraction(1, 2))
        return ONE - out if op == "ts_down_ratio" else out

    if op not in {"ts_streak", "ts_run_length"}:
        return each_window(g, [x], w + 1, lambda vs: ratio(vs[0]))
    result = [WAIT] * g.length
    for t in range(1, g.length):
        used = [x[t], x[t - 1]]

        def scan():
            d = sign(x[t].bound - x[t - 1].bound)
            count = 1
            if d:
                for i in range(t - 2, max(-1, t - w - 1), -1):
                    g.spend()
                    used.append(x[i])
                    if (
                        is_missing(x[i])
                        or sign(values_of([x[i + 1], x[i]])[0] - x[i].bound) != d
                    ):
                        break
                    count += 1
            return Cell(P(d * count), latest(used), discrete=True)

        result[t] = (
            attempt(scan, used)
            if all(c.bound is not None for c in used)
            else g.cell(used, lambda _: ZERO)
        )
    return result


def lead_lag(g, op, x, y, w, max_lag):
    if max_lag >= w:
        problem("INPUT_ERROR", "maxLag must be smaller than w")
    out = [WAIT] * g.length
    for t in range(w - 1 + max_lag, g.length - max_lag):
        g.spend((2 * max_lag + 1) * w)
        xw = x[t - w + 1 : t + 1]
        spans = [
            [y[i - k] for i in range(t - w + 1, t + 1)]
            for k in range(-max_lag, max_lag + 1)
        ]
        deps = xw + [c for window in spans for c in window]

        def choose():
            best = None
            for k in sorted(range(-max_lag, max_lag + 1), key=lambda i: (abs(i), i)):
                ys = spans[k + max_lag]
                if any(is_missing(c) for c in (*xw, *ys)):
                    continue
                v = values_of([*xw, *ys])
                if all(z == v[0] and z.lower == z.upper for z in v[:w]) or all(
                    z == v[w] and z.lower == z.upper for z in v[w:]
                ):
                    continue
                xa, ya = v[:w], v[w:]
                mx, my = avg(xa), avg(ya)
                da, db = [a - mx for a in xa], [b - my for b in ya]
                product = total(map(square, da)) * total(map(square, db))
                cov = total(a * b for a, b in zip(da, db))
                # Squared correlation preserves the ranking and proves rational ties.
                score = div(square(cov), product)
                if best is None or less(best[2], score):
                    best = k, div(cov, sqrt(product, g.digits)), score
            if best is None:
                problem("DOMAIN_ERROR", "no defined lag correlations")
            return Cell(
                P(best[0]) if op == "lead_lag_best_lag" else best[1],
                latest(deps),
                discrete=op == "lead_lag_best_lag",
            )

        out[t] = attempt(choose, deps)
    for t in range(max(w - 1 + max_lag, g.length - max_lag), g.length):
        out[t] = Cell(
            state="AWAITING_DATA", reason="signed lag search needs additional rows"
        )
    return out


def solve_bound(g, matrix, rhs):
    n = len(rhs)
    g.spend(n**3)
    a = np.array([[float((v.lower + v.upper) / 2) for v in row] for row in matrix])
    b = np.array([float((v.lower + v.upper) / 2) for v in rhs])
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        problem("NUMERIC_INSTABILITY", "finite matrix preconditioner unavailable")
    try:
        inverse = np.linalg.inv(a)
        solution = np.linalg.solve(a, b)
        if not (np.isfinite(inverse).all() and np.isfinite(solution).all()):
            problem("NUMERIC_INSTABILITY", "finite matrix preconditioner unavailable")
        return linear_solution_bounds(matrix, rhs, solution.tolist(), inverse.tolist())
    except (np.linalg.LinAlgError, PrecisionUnverified) as exc:
        problem("NUMERIC_INSTABILITY", str(exc))


def hp(g, x, w, lam, cycle):
    if lam < 0:
        problem("INPUT_ERROR", "HP lambda must be nonnegative")
    if w > g.length:
        return [WAIT] * g.length
    g.spend(w * w)
    matrix = [[P(int(i == j)) for j in range(w)] for i in range(w)]
    diff = [1, -2, 1]
    for k in range(w - 2):
        for i in range(3):
            for j in range(3):
                matrix[k + i][k + j] = matrix[k + i][k + j] + P(lam * diff[i] * diff[j])

    def calculate(vs):
        tr = solve_bound(g, matrix, vs[0])[-1]
        return vs[0][-1] - tr if cycle else tr

    return each_window(g, [x], w, calculate)


def evaluate_cross_section(g, op, args):
    scalar_ops = {
        "cs_mean",
        "cs_sum",
        "cs_min",
        "cs_max",
        "cs_std",
        "cs_median",
        "cs_range",
        "cs_quantile",
        "cs_dispersion",
        "cs_iqr",
        "cs_high_low_spread",
        "cs_concentration",
        "cs_breadth",
        "cs_top_contribution",
        "cs_tail_contribution",
    }
    param_ops = {
        "cs_std",
        "cs_quantile",
        "cs_high_low_spread",
        "cs_top_contribution",
        "cs_tail_contribution",
        "winsorize_cs",
        "winsorize_mad_cs",
    }
    params = args[1:] if op in param_ops else []
    inputs = args[:1] if op in param_ops else args
    config = [parameter(p) for p in params]
    out = []
    for t in range(g.length):
        source = [x[t] if isinstance(x, list) else x for x in inputs]
        width = max((len(v) if isinstance(v, list) else 1 for v in source), default=1)
        vectors = [v if isinstance(v, list) else [v] for v in source]
        if any(len(v) != width for v in vectors):
            problem("INPUT_ERROR", "cross-sectional inputs must have aligned entities")
        flat = [c for v in vectors for c in v] + params
        if any(c.bound is None and not is_missing(c) for c in flat):
            bad = next(c for c in flat if c.bound is None and not is_missing(c))
            out.append(
                [bad] * width
                if op not in scalar_ops and any(isinstance(x, list) for x in source)
                else bad
            )
            continue
        idx = [j for j in range(width) if all(v[j].bound is not None for v in vectors)]
        g.spend(width)

        def calculate():
            if not idx:
                problem("INPUT_MISSING", "no valid cross-sectional pairs")
            vs = [[v[j].bound for j in idx] for v in vectors]
            x = vs[0]
            if op == "cs_rank_corr":
                if len(idx) < 3:
                    problem(
                        "DOMAIN_ERROR", "rank correlation needs at least three pairs"
                    )
                return [
                    correlation(coincident_ranks(x), coincident_ranks(vs[1]), g.digits)
                ] * len(idx)
            if op == "cs_resid2":
                n = len(idx)
                if n < 4:
                    problem(
                        "DOMAIN_ERROR",
                        "residual fit needs at least four complete observations",
                    )
                design = [[ONE, a, b] for a, b in zip(vs[1], vs[2])]
                g.spend((n + 3) ** 2)
                matrix = [
                    [P(int(i == j)) for j in range(n)] + design[i] for i in range(n)
                ]
                matrix += [[row[j] for row in design] + [ZERO] * 3 for j in range(3)]
                return solve_bound(g, matrix, x + [ZERO] * 3)[:n]
            if op in {"cs_rank", "cs_pct"}:
                ranks = coincident_ranks(x)
                if op == "cs_rank":
                    return ranks
                return [
                    P("0.5") if len(x) == 1 else (r - ONE) / P(len(x) - 1)
                    for r in ranks
                ]
            if op == "cs_median":
                return quantile(x, Fraction(1, 2))
            if op == "cs_range":
                return extreme(x, True) - extreme(x, False)
            if op == "cs_quantile":
                return quantile(x, config[0])
            if op == "cs_dispersion":
                if len(x) < 2:
                    problem("DOMAIN_ERROR", "dispersion needs two assets")
                return div(sqrt(variance(x, 1), g.digits), absolute(avg(x)))
            if op in {"cs_iqr", "cs_high_low_spread"}:
                p = Fraction(1, 4) if op == "cs_iqr" else config[0]
                if not 0 < p <= Fraction(1, 2):
                    problem("INPUT_ERROR", "tail fraction must be in (0,0.5]")
                return quantile(x, 1 - p) - quantile(x, p)
            if op == "cs_breadth":
                return P(Fraction(sum(less(ZERO, z) for z in x), len(x)))
            if op in {
                "cs_concentration",
                "cs_top_contribution",
                "cs_tail_contribution",
            }:
                magnitude = [absolute(z) for z in x]
                mass = total(magnitude)
                if op == "cs_concentration":
                    return total(square(div(z, mass)) for z in magnitude)
                p = config[0]
                if not 0 < p <= 1:
                    problem("INPUT_ERROR", "top contribution requires 0 < p <= 1")
                return div(total(order(magnitude)[-max(1, floor(p * len(x))) :]), mass)
            if op in {"winsorize_cs", "winsorize_mad_cs"}:
                lo, hi = winsorize(op, x, config)
                return [clip(z, lo, hi) for z in x]
            if op == "cs_resid":
                if len(x) < 3:
                    problem("DOMAIN_ERROR", "cross-sectional fit requires three assets")
                _, _, fit = regression(x, vs[1], False)
                return [a - b for a, b in zip(x, fit)]
            if op in {"cs_group_demean", "cs_group_zscore", "cs_industry_neutral"}:
                groups = {}
                for i, group in enumerate(vs[1]):
                    groups.setdefault(point(group), []).append(i)
                result = [None] * len(x)
                for group in groups.values():
                    vals = [x[i] for i in group]
                    m = avg(vals)
                    if op == "cs_group_zscore":
                        if len(vals) < 2:
                            continue
                        v = variance(vals, 1)
                        if v == ZERO:
                            continue
                        denom = sqrt(v, g.digits)
                        result_group = [div(z - m, denom) for z in vals]
                    else:
                        result_group = [z - m for z in vals]
                    for i, value in zip(group, result_group):
                        result[i] = value
                return result
            if op in {
                "cs_mean",
                "cs_sum",
                "cs_min",
                "cs_max",
                "cs_std",
                "cs_demean",
                "cs_zscore",
            }:
                if op == "cs_mean":
                    return avg(x)
                if op == "cs_sum":
                    return total(x)
                if op in {"cs_min", "cs_max"}:
                    return extreme(x, op == "cs_max")
                mean = avg(x)
                if op == "cs_demean":
                    return [v - mean for v in x]
                ddof = 1
                if op == "cs_std" and config:
                    ddof = config[0]
                if len(x) <= ddof or ddof not in {0, 1}:
                    problem(
                        "DOMAIN_ERROR",
                        "insufficient cross-sectional degrees of freedom",
                    )
                sd = sqrt(variance(x, ddof), g.digits)
                return sd if op == "cs_std" else [div(v - mean, sd) for v in x]
            problem("UNVERIFIED", f"missing cross-sectional reference for {op}")

        # ddof is a scalar configuration argument rather than an asset column.
        try:
            result = calculate()
        except ReferenceIssue as exc:
            rejected = Cell(ready=latest(flat), state=exc.state, reason=exc.reason)
            scalar = op in scalar_ops
            out.append(
                rejected
                if scalar or not any(isinstance(x, list) for x in source)
                else [rejected] * width
            )
            continue
        stamp = latest(flat)
        if isinstance(result, list):
            filled = [
                Cell(
                    ready=stamp,
                    state="INPUT_MISSING",
                    reason="omitted incomplete asset",
                )
            ] * width
            for j, v in zip(idx, result):
                filled[j] = (
                    Cell(compact(v, g.digits), stamp, discrete=op in DISCRETE)
                    if v is not None
                    else Cell(
                        ready=stamp,
                        state="DOMAIN_ERROR",
                        reason="group has no defined standard score",
                    )
                )
            out.append(
                filled if any(isinstance(x, list) for x in source) else filled[0]
            )
        else:
            out.append(Cell(compact(result, g.digits), stamp))
    return out


def evaluate_series(g, op, inputs, raw_params):
    x = inputs[0]
    params = [parameter(p) for p in raw_params]
    if op in LAGS:
        return lagged(g, op, x, params)
    if op in LEAD:
        return lead_lag(
            g,
            op,
            *inputs,
            parameter(raw_params[0], 3, True),
            parameter(raw_params[1], 1, True),
        )
    if op in DIRECTIONS:
        return directions(
            g,
            op,
            x,
            parameter(
                raw_params[0], 2 if op == "ts_direction_consistency" else 1, True
            ),
        )
    if op == "ts_autocorr":
        w = parameter(raw_params[0], 3, True)
        lag = parameter(raw_params[1], 1, True)
        if lag >= w:
            problem("INPUT_ERROR", "autocorrelation lag must be smaller than window")
        out = [WAIT] * g.length
        pairs = w - lag
        for t in range(w - 1, g.length):
            left = x[t - w + 1 : t - lag + 1]
            right = x[t - pairs + 1 : t + 1]
            out[t] = g.cell(left + right, lambda v: correlation(v[:pairs], v[pairs:], g.digits))
            g.spend(2 * pairs)
        return out
    if op in {"winsorize_ts", "winsorize_mad_ts"}:
        w = parameter(raw_params[-1], 2 if "mad" in op else 1, True)
        return each_window(g, inputs, w, lambda v: window_value(g, op, v, params[:-1]))
    if op in {"cross_above", "cross_below"}:
        a, b = inputs
        out = [g.cell([a[0], b[0]], lambda _: ZERO, True)]
        for i in range(1, g.length):

            def cross(v):
                now_a, now_b, prev_a, prev_b = v
                above = op == "cross_above"
                return (
                    P(int(less(now_b, now_a) and not less(prev_b, prev_a)))
                    if above
                    else P(int(less(now_a, now_b) and not less(prev_a, prev_b)))
                )

            out.append(g.cell([a[i], b[i], a[i - 1], b[i - 1]], cross, True))
        return out
    if op in {"ma_diff", "ma_ratio", "ts_vol_of_vol", "corr_change", "mean_z"}:
        w = parameter(
            raw_params[0],
            2 if op in {"ts_vol_of_vol", "corr_change", "mean_z"} else 1,
            True,
        )
        if op == "mean_z":
            return each_window(
                g,
                inputs,
                w,
                lambda vs: avg(
                    [div(v[-1] - avg(v), sqrt(variance(v, 1), g.digits)) for v in vs]
                ),
            )
        if op == "corr_change":
            corr = each_window(g, inputs, w, lambda vs: correlation(*vs, g.digits))
            return pairwise(g, corr, [WAIT] * w + corr, lambda a, b: a - b)
        wb = parameter(raw_params[1], 2 if op == "ts_vol_of_vol" else 1, True)
        if op == "ts_vol_of_vol":
            std = lambda v: sqrt(variance(v[0], 1), g.digits)
            return each_window(g, [each_window(g, inputs, w, std)], wb, std)
        a = each_window(g, inputs, w, lambda vs: avg(vs[0]))
        b = each_window(g, inputs, wb, lambda vs: avg(vs[0]))
        return pairwise(g, a, b, lambda a, b: a - b if op == "ma_diff" else div(a, b))
    if op in WINDOW:
        minimum = (
            4
            if op == "ts_kurt"
            else 3
            if op in {"ts_skew", "ts_jump_fraction", "rolling_rank_corr"}
            else 2
            if op
            in {
                "ts_std",
                "ts_variance",
                "ts_zscore",
                "ts_cv",
                "rolling_corr",
                "price_volume_corr",
                "price_oi_corr",
            }
            else 1
        )
        w = parameter(raw_params[0], minimum, True)
        return each_window(
            g,
            inputs,
            w,
            lambda v: window_value(g, op, v, params[1:]),
            discrete=op in DISCRETE,
        )
    if op == "pca_score":
        from .certification_special import principal_score

        if not 2 <= len(inputs) <= 16:
            problem("UNVERIFIED", "PCA reference requires two to sixteen variables")
        return each_window(
            g,
            inputs,
            parameter(raw_params[0], 2, True),
            lambda v: principal_score(g, v),
        )
    if op in {"ts_hp_trend", "ts_hp_cycle"}:
        return hp(
            g, x, parameter(raw_params[0], 4, True), params[1], op == "ts_hp_cycle"
        )
    if op in SMOOTH:
        return smooth_series(g, op, x, raw_params, params)
    from .certification_indicators import indicator

    return indicator(g, op, inputs, raw_params, params)


def smooth_series(g, op, x, raw, params):
    if op in {"ema", "ewma", "ema_halflife"}:
        if op == "ema":
            w = parameter(raw[0], 1, True)
            return smoother(g, x, w, P(Fraction(2, w + 1)))
        alpha = params[0]
        if op == "ema_halflife":
            if alpha <= 0:
                problem("INPUT_ERROR", "half-life must be positive")
            return smoother(g, x, 1, ONE - powers(P(2), P(-1 / alpha), g.digits))
        if not 0 < alpha <= 1:
            problem("INPUT_ERROR", "EWMA alpha must be in (0,1]")
        return smoother(g, x, 1, P(alpha))
    if op == "ts_seasonal_adjust":
        period = parameter(raw[0], 2, True)
        out = [WAIT] * g.length
        sums, counts, seen = {}, {}, {}
        for i, c in enumerate(x):
            g.spend()
            key = i % period
            history = sums.get(key, ZERO)
            when = seen.get(key)
            deps = [c, Cell(ready=when)]
            old = counts.get(key, 0)
            if i >= period:
                if not old:
                    out[i] = Cell(
                        ready=latest(deps),
                        state="INPUT_MISSING",
                        reason="no finite seasonal history",
                    )
                else:
                    out[i] = g.cell(
                        [c, Cell(history / P(old), when)], lambda v: div(*v) - ONE
                    )
            if c.bound is not None:
                counts[key] = old + 1
                sums[key] = compact(history + c.bound, g.digits)
            elif not is_missing(c):
                # An unresolved dependency cannot be discarded as missing.
                return [
                    Cell(
                        state="UNVERIFIED",
                        reason="seasonal history has an unresolved dependency",
                    )
                ] * g.length
            seen[key] = latest(deps)
        return out
    a, b = params
    if (op == "ts_kalman" and not (a >= 0 and b > 0)) or (
        op == "ts_holt" and not (0 < a <= 1 and 0 <= b < 1)
    ):
        problem("INPUT_ERROR", f"invalid {op} parameters")
    out = [WAIT] * g.length
    state, second, reset = None, Cell(ZERO), Cell(ZERO)
    seeded_trend = False
    for i, x0 in enumerate(x):
        if x0.bound is None:
            if is_missing(x0):
                reset = Cell(ZERO, x0.ready)
                state, second, seeded_trend = None, Cell(ZERO), False
                out[i] = x0
            else:
                state = g.cell([x0, reset if state is None else state], avg)
                out[i] = state
            continue
        if state is None:
            state = g.cell([x0, reset], lambda v: v[0])
        elif op == "ts_kalman":
            pred = g.cell([second], lambda v: v[0] + P(a))
            gain = g.cell([pred], lambda v: div(v[0], v[0] + P(b)))
            state = g.cell([state, gain, x0], lambda v: v[0] + v[1] * (v[2] - v[0]))
            second = g.cell([pred, gain], lambda v: (ONE - v[1]) * v[0])
        elif not seeded_trend:
            seeded_trend = True
            second = g.cell([state, x0], lambda v: v[1] - v[0])
            state = g.cell([x0, second], lambda v: v[0])
        else:
            old = state
            state = g.cell(
                [state, second, x0],
                lambda v: P(a) * v[2] + P(1 - a) * (v[0] + v[1]),
            )
            second = g.cell(
                [state, old, second],
                lambda v: P(b) * (v[0] - v[1]) + P(1 - b) * v[2],
            )
        out[i] = state
    return out
