"""Independent technical indicators built from reference windows and scans."""

from fractions import Fraction

from .certification_reference import (
    ONE,
    ZERO,
    Cell,
    P,
    absolute,
    avg,
    coincident_ranks,
    div,
    equal,
    extreme,
    latest,
    less,
    log,
    parameter,
    problem,
    sqrt,
    square,
    total,
    values_of,
    variance,
)
from .certification_series import (
    WAIT,
    each_window,
    is_missing,
    pairwise,
    sign,
    smoother,
)


def tr(g, h, l, c):
    out = []
    for i, (hi, lo) in enumerate(zip(h, l)):
        if i == 0:
            out.append(g.cell([hi, lo], lambda v: v[0] - v[1]))
        else:
            out.append(
                g.cell(
                    [hi, lo, c[i - 1]],
                    lambda v: extreme(
                        [v[0] - v[1], absolute(v[0] - v[2]), absolute(v[1] - v[2])],
                        True,
                    ),
                )
            )
    return out


def adjacent(g, x, fn):
    return [WAIT] + [
        g.cell([x[i], x[i - 1]], lambda v: fn(*v)) for i in range(1, g.length)
    ]


def check_range(v, high):
    lows = v[1]
    ranks = coincident_ranks(v[0] if high else lows)
    wanted = (max if high else min)(x.lower for x in ranks)
    return P(
        Fraction(
            100 * next(i for i, x in enumerate(ranks) if x.lower == wanted),
            len(ranks) - 1,
        )
    )


def accumulate(g, values, initial=None):
    state = initial
    result = []
    for c in values:
        state = c if state is None else g.cell([state, c], lambda v: v[0] + v[1])
        result.append(state)
    return result


def indicator(g, op, inputs, raw, params):
    x = inputs[0]
    d = g.digits

    def width(i=0, minimum=1):
        return parameter(raw[i], minimum, True)

    def sma(series, w):
        return each_window(g, [series], w, lambda v: avg(v[0]))

    def ema(series, w):
        return smoother(g, series, w, P(Fraction(2, w + 1)))

    def wilder(series, w, late=True, start=0):
        return smoother(g, series, w, P(Fraction(1, w)), late=late, start=start)

    def transform(x, fn, discrete=False):
        return [g.cell([v], lambda r: fn(r[0]), discrete) for v in x]

    def shape(fn, inputs, discrete=False):
        return [g.cell(list(row), fn, discrete) for row in zip(*inputs)]

    def ratio(gain, loss, neutral, subtract=False):
        den = gain + loss
        return (
            P(neutral)
            if not less(ZERO, den)
            else P(100) * div(gain - loss if subtract else gain, den)
        )

    if op in {"true_range", "atr", "atr_sma"}:
        r = tr(g, *inputs)
        return (
            r
            if op == "true_range"
            else wilder(r, width())
            if op == "atr"
            else sma(r, width())
        )
    if op in {"rsi", "rsi_sma", "cmo"}:
        w = width(0, 2)
        diff = adjacent(g, x, lambda a, b: a - b)
        up = transform(diff, lambda v: extreme([v, ZERO], True))
        down = transform(diff, lambda v: extreme([ZERO - v, ZERO], True))
        if op == "rsi":
            return pairwise(
                g,
                wilder(up, w, False, 1),
                wilder(down, w, False, 1),
                lambda a, b: ratio(a, b, 50),
            )
        return each_window(
            g,
            [up, down],
            w,
            lambda v: ratio(
                total(v[0]), total(v[1]), 0 if op == "cmo" else 50, op == "cmo"
            ),
        )
    if op in {"stoch_k", "stoch_d", "williams_r"}:

        def stoch(v):
            hi, lo = extreme(v[0], True), extreme(v[1], False)
            close = v[2][-1]
            if equal(hi, lo):
                return P(-50 if op == "williams_r" else 50)
            return P(100) * div(
                close - hi if op == "williams_r" else close - lo, hi - lo
            )

        k = each_window(g, inputs, width(), stoch)
        return sma(k, width(1)) if op == "stoch_d" else k
    if op in {"cci", "mfi", "vwap_rolling"}:
        tp = shape(lambda v: avg(v[:3]), inputs)
        if op == "cci":

            def cci(vs):
                v = vs[0]
                m = avg(v)
                mad = avg([absolute(a - m) for a in v])
                return ZERO if mad == ZERO else div(v[-1] - m, P("0.015") * mad)

            return each_window(g, [tp], width(), cci)
        volume = inputs[3]
        pv = pairwise(g, tp, volume, lambda a, b: a * b)
        if op == "vwap_rolling":
            return each_window(
                g, [pv, volume], width(), lambda v: div(total(v[0]), total(v[1]))
            )
        previous = [WAIT] + tp[:-1]
        pos = shape(lambda v: v[2] if less(v[1], v[0]) else ZERO, [tp, previous, pv])
        neg = shape(lambda v: v[2] if less(v[0], v[1]) else ZERO, [tp, previous, pv])

        def flow(v):
            a, b = total(v[0]), total(v[1])
            return P(50) if equal(a + b, ZERO) else P(100) * div(a, a + b)

        return each_window(g, [pos, neg], width(), flow)
    if op in {"keltner_mid", "keltner_upper", "keltner_lower", "vol_squeeze"}:
        if op == "vol_squeeze":
            w = width(0, 2)
            mid = sma(inputs[2], w)
            atr = wilder(tr(g, *inputs), w)
            std = each_window(g, [inputs[2]], w, lambda v: sqrt(variance(v[0], 1), d))
            mult = P(params[1] if len(params) > 1 else 2)

            def squeeze(v):
                mean, a, sd = v
                if equal(mean, ZERO) or equal(a, ZERO):
                    problem("DOMAIN_ERROR", "zero volatility normalization")
                return P(
                    int(
                        less(
                            div(P(2) * mult * sd, absolute(mean)),
                            div(P(2) * mult * a, absolute(mean)),
                        )
                    )
                )

            return shape(squeeze, [mid, atr, std], True)
        mid = ema(inputs[2], width())
        atr_w = width(1)
        if op == "keltner_mid":
            return mid
        atr = wilder(tr(g, *inputs), atr_w)
        m = P(params[2] if len(params) > 2 else 2)
        return pairwise(
            g, mid, atr, lambda a, b: a + m * b if op == "keltner_upper" else a - m * b
        )
    if op == "obv":
        c, v = inputs
        changes = [g.cell([c[0], v[0]], lambda r: r[1])]
        changes += shape(lambda r: P(sign(r[0] - r[1])) * r[2], [c[1:], c[:-1], v[1:]])
        return accumulate(g, changes)
    if op in {"ad_line", "cmf"}:

        def mf(v):
            hi, lo, c, vv = v
            return ZERO if equal(hi, lo) else div((c - lo) - (hi - c), hi - lo) * vv

        flow = shape(mf, inputs)
        return (
            accumulate(g, flow)
            if op == "ad_line"
            else each_window(
                g, [flow, inputs[3]], width(), lambda v: div(total(v[0]), total(v[1]))
            )
        )
    if op.startswith("macd_"):
        fast, slow = width(), width(1)
        if fast >= slow:
            problem("INPUT_ERROR", "MACD requires fast < slow")
        line = pairwise(g, ema(x, fast), ema(x, slow), lambda a, b: a - b)
        if op == "macd_line":
            return line
        signal = ema(line, width(2))
        return (
            signal
            if op == "macd_signal"
            else pairwise(g, line, signal, lambda a, b: a - b)
        )
    if op in {"ma_cross_up", "ma_cross_down", "ma_bull_stack"}:
        a, b = sma(x, width()), sma(x, width(1))
        if op == "ma_bull_stack":
            return shape(
                lambda v: P(int(less(v[1], v[0]) and less(v[2], v[1]))),
                [a, b, sma(x, width(2))],
                True,
            )

        def cross(v):
            now_a, now_b, prev_a, prev_b = v
            if op == "ma_cross_up":
                return P(int(less(now_b, now_a) and not less(prev_b, prev_a)))
            return P(int(less(now_a, now_b) and not less(prev_a, prev_b)))

        return shape(cross, [a, b, [WAIT] + a[:-1], [WAIT] + b[:-1]], True)
    if op == "trix":
        w = width()
        return adjacent(
            g, ema(ema(ema(x, w), w), w), lambda a, b: P(100) * (div(a, b) - ONE)
        )
    if op == "tsi":
        w1, w2 = width(), width(1)
        ret = adjacent(g, x, lambda a, b: div(a, b) - ONE)
        mag = transform(ret, absolute)
        return pairwise(
            g,
            ema(ema(ret, w1), w2),
            ema(ema(mag, w1), w2),
            lambda a, b: ZERO if equal(b, ZERO) else P(100) * div(a, b),
        )
    if op.startswith("breakout_") or op.startswith("false_breakout_"):
        upper = op.endswith("_up")
        w = width()
        edges = each_window(g, [x], w, lambda v: extreme(v[0], upper), offset=1)
        breaks = pairwise(
            g, x, edges, lambda a, b: P(int(less(b, a) if upper else less(a, b))), True
        )
        if not op.startswith("false"):
            return breaks
        k = width(1)
        out = [WAIT] * g.length
        for t in range(w, g.length):
            g.spend(k if k < g.length else g.length)
            prior = list(range(max(w, t - k + 1), t))
            deps = [x[t]] + [breaks[j] for j in prior]
            for j in prior:
                if breaks[j].bound == ONE:
                    deps.append(edges[j])
            if x[t].bound is None:
                out[t] = x[t]
                continue

            def false_break():
                for j in prior:
                    b = breaks[j]
                    if not is_missing(b):
                        values_of([b])
                    if b.bound == ONE and (
                        less(x[t].bound, edges[j].bound)
                        if upper
                        else less(edges[j].bound, x[t].bound)
                    ):
                        return ONE
                return ZERO

            from .certification_reference import attempt

            out[t] = attempt(
                lambda: Cell(false_break(), latest(deps), discrete=True), deps
            )
        return out
    if op in {"bearish_divergence", "bullish_divergence"}:
        high = op == "bearish_divergence"
        w = width(0, 2)

        def divergence(v):
            p0, p1 = extreme(v[0][:w], high), extreme(v[0][w:], high)
            i0, i1 = extreme(v[1][:w], high), extreme(v[1][w:], high)
            return P(
                int(
                    (less(p0, p1) and less(i1, i0))
                    if high
                    else (less(p1, p0) and less(i0, i1))
                )
            )

        return each_window(g, inputs, 2 * w, divergence, discrete=True)
    if op in {"adx", "plus_di", "minus_di"}:
        h, l, c = inputs
        w = width(0, 2)
        atr = wilder(tr(g, h, l, c), w)
        prev_h, prev_l = [WAIT] + h[:-1], [WAIT] + l[:-1]

        def dm(v, plus):
            up, down = v[0] - v[2], v[3] - v[1]
            a, b = (up, down) if plus else (down, up)
            return a if less(b, a) and less(ZERO, a) else ZERO

        def di(plus):
            return pairwise(
                g,
                wilder(shape(lambda v: dm(v, plus), [h, l, prev_h, prev_l]), w),
                atr,
                lambda a, b: P(100) * div(a, b),
            )

        if op != "adx":
            return di(op == "plus_di")
        dx = pairwise(
            g,
            di(True),
            di(False),
            lambda a, b: (
                ZERO if equal(a + b, ZERO) else P(100) * div(absolute(a - b), a + b)
            ),
        )
        # DX is absent when TR is zero, which the final smoother treats as a gap.
        dx = [
            Cell(ready=c.ready, state="INPUT_MISSING", reason=c.reason)
            if c.state == "DOMAIN_ERROR"
            else c
            for c in dx
        ]
        return wilder(dx, w)
    if op.startswith("boll_"):
        w = width(0, 1 if op == "boll_mid" else 2)
        k = P(params[1] if len(params) > 1 else 2)

        def boll(vs):
            v = vs[0]
            m = avg(v)
            if op == "boll_mid":
                return m
            sd = sqrt(variance(v, 1), d)
            if op == "boll_std":
                return sd
            upper, lower = m + k * sd, m - k * sd
            if op == "boll_upper":
                return upper
            if op == "boll_lower":
                return lower
            if op == "boll_bandwidth":
                return div(P(2) * k * sd, absolute(m))
            return (
                P("0.5")
                if k == ZERO or sd == ZERO
                else div(v[-1] - lower, upper - lower)
            )

        return each_window(g, [x], w, boll)
    if op == "volume_oscillator":
        a, b = sma(x, width()), sma(x, width(1))
        return pairwise(g, a, b, lambda a, b: P(100) * div(a - b, b))
    if op.startswith("donchian_"):
        w = width()
        if op in {"donchian_high", "donchian_low"}:
            return each_window(
                g, inputs, w, lambda vs: extreme(vs[0], op == "donchian_high")
            )

        def channel(vs):
            hi, lo = extreme(vs[0], True), extreme(vs[1], False)
            if op == "donchian_mid":
                return (hi + lo) / P(2)
            return P("0.5") if equal(hi, lo) else div(vs[2][-1] - lo, hi - lo)

        return each_window(g, inputs, w, channel)
    if op in {"aroon_up", "aroon_down"}:
        w = width(0, 2)

        def aroon(v):
            r = coincident_ranks(v[0])
            edge = (max if op == "aroon_up" else min)(z.lower for z in r)
            return P(
                Fraction(
                    100 * next(i for i, z in enumerate(r) if z.lower == edge), w - 1
                )
            )

        return each_window(g, [x], w, aroon)
    if op in {"hist_vol", "parkinson_vol", "garman_klass_vol"}:
        w = width(0, 2 if op == "hist_vol" else 1)
        ann = P(params[1] if len(params) > 1 else 252)

        def logarithmic_ratio(a, b):
            if a.lower <= 0 or b.lower <= 0:
                problem(
                    "DOMAIN_ERROR"
                    if a.upper <= 0 or b.upper <= 0
                    else "DOMAIN_UNCERTAIN",
                    "volatility requires positive prices",
                )
            return log(div(a, b), d)

        if op == "hist_vol":
            if ann.lower <= 0:
                problem("INPUT_ERROR", "annualization must be positive")
            ret = adjacent(g, x, logarithmic_ratio)
            return each_window(g, [ret], w, lambda v: sqrt(variance(v[0], 1) * ann, d))
        if op == "parkinson_vol":
            q = pairwise(g, *inputs, lambda a, b: square(logarithmic_ratio(a, b)))
            return each_window(
                g, [q], w, lambda v: sqrt(avg(v[0]) * ann / (P(4) * P(2).ln(d)), d)
            )
        q = shape(
            lambda v: (
                P("0.5") * square(logarithmic_ratio(v[1], v[2]))
                - (P(2) * P(2).ln(d) - ONE) * square(logarithmic_ratio(v[3], v[0]))
            ),
            inputs,
        )
        return each_window(
            g, [q], w, lambda v: sqrt(extreme([ZERO, avg(v[0])], True) * ann, d)
        )
    problem("UNVERIFIED", f"no indicator definition for {op}")
