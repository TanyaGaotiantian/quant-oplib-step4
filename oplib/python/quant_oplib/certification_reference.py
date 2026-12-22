"""Independent mathematical evaluation of the certification graph."""

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from math import floor

from .precision_controls import (
    Interval,
    PrecisionUnverified,
    average_ranks,
    observe_intervals,
    strict_less,
)

P = Interval.exact
ZERO, ONE = P(0), P(1)
MISSING = {"WARMUP", "INPUT_MISSING"}


@dataclass(frozen=True)
class Cell:
    bound: Interval | None = None
    ready: object = None
    state: str = "PASS"
    reason: str | None = None
    discrete: bool = False


class ReferenceIssue(Exception):
    def __init__(self, state, reason):
        self.state, self.reason = state, reason
        super().__init__(reason)


def latest(cells):
    return max((c.ready for c in cells if c.ready is not None), default=None)


def problem(state, reason):
    raise ReferenceIssue(state, reason)


def values_of(cells):
    for cell in cells:
        if cell.bound is None:
            problem(cell.state, cell.reason)
    return [cell.bound for cell in cells]


def point(value):
    if value.lower != value.upper:
        problem("THRESHOLD_UNCERTAIN", "an exact value is required for this decision")
    return value.lower


def nonzero(x):
    if x.lower == x.upper == 0:
        return False
    if x.lower > 0 or x.upper < 0:
        return True
    problem("THRESHOLD_UNCERTAIN", "condition may be zero")


def less(a, b):
    try:
        return strict_less(a, b)
    except PrecisionUnverified as exc:
        problem("THRESHOLD_UNCERTAIN", str(exc))


def equal(a, b):
    if a.upper < b.lower or b.upper < a.lower:
        return False
    if a.lower == a.upper == b.lower == b.upper:
        return True
    problem("THRESHOLD_UNCERTAIN", "equality changes within the interval")


def div(a, b):
    if b.lower <= 0 <= b.upper:
        problem(
            "DOMAIN_ERROR" if b == ZERO else "DOMAIN_UNCERTAIN",
            "denominator contains zero",
        )
    return a / b


def sqrt(x, digits):
    if x.upper < 0 or x.lower < 0:
        problem(
            "DOMAIN_ERROR" if x.upper < 0 else "DOMAIN_UNCERTAIN",
            "square root requires x >= 0",
        )
    if x.lower == x.upper:
        from math import isqrt

        n, d = isqrt(x.lower.numerator), isqrt(x.lower.denominator)
        if Fraction(n * n, d * d) == x.lower:
            return P(Fraction(n, d))
    return x.sqrt(digits)


def log(x, digits):
    if x.lower <= 0:
        problem(
            "DOMAIN_ERROR" if x.upper <= 0 else "DOMAIN_UNCERTAIN",
            "logarithm requires x > 0",
        )
    return x.ln(digits)


def total(xs):
    return sum(xs, ZERO)


def avg(xs):
    return total(xs) / P(len(xs))


def absolute(x):
    return Interval(*x.abs_bounds())


def extreme(xs, largest):
    get = max if largest else min
    return Interval(get(x.lower for x in xs), get(x.upper for x in xs))


def square(x):
    y = absolute(x)
    return y * y


def variance(xs, ddof):
    mean = avg(xs)
    return total(square(x - mean) for x in xs) / P(len(xs) - ddof)


def correlation(xs, ys, digits):
    mx, my = avg(xs), avg(ys)
    x, y = [v - mx for v in xs], [v - my for v in ys]
    result = div(
        total(a * b for a, b in zip(x, y)),
        sqrt(total(map(square, x)) * total(map(square, y)), digits),
    )
    return Interval(max(-1, result.lower), min(1, result.upper))


def coincident_ranks(xs):
    try:
        return average_ranks(xs)
    except PrecisionUnverified as exc:
        problem("THRESHOLD_UNCERTAIN", str(exc))


def parameter(cell, minimum=None, integer=False):
    if not isinstance(cell, Cell):
        problem("INPUT_ERROR", "parameter must be scalar")
    value = point(values_of([cell])[0])
    if (minimum is not None and value < minimum) or (
        integer and value.denominator != 1
    ):
        problem("INPUT_ERROR", "parameter outside its registered domain")
    return int(value) if integer else value


def validate_parameter_contract(op, args, rules):
    for rule in rules:
        i = rule["index"]
        if i >= len(args):
            continue
        value = parameter(args[i], integer=rule.get("integer", False))
        lower, upper = rule.get("min"), rule.get("max")
        if (
            lower is not None and (value < lower or rule.get("minExclusive") and value == lower)
            or upper is not None and (value > upper or rule.get("maxExclusive") and value == upper)
            or "lessThanArgument" in rule and value >= parameter(args[rule["lessThanArgument"]])
            or "atMostArgument" in rule and value > parameter(args[rule["atMostArgument"]])
        ):
            problem("INPUT_ERROR", f"{op} argument #{i + 1} violates its registered parameter constraints")


def amap(fn, args):
    """Time-major broadcasting of scalars, vectors, and same-size panels."""
    sequences = [x for x in args if isinstance(x, list)]
    if not sequences:
        return fn(args)
    return [
        amap(fn, [x[i] if isinstance(x, list) else x for x in args])
        for i in range(len(sequences[0]))
    ]


def rows(value, length):
    return value if isinstance(value, list) else [value] * length


def compact(value, digits):
    if max(
        abs(x.numerator).bit_length() + x.denominator.bit_length()
        for x in (value.lower, value.upper)
    ) <= max(1024, digits * 8):
        return value

    def convert(bound, rounding):
        return Fraction(
            Context(prec=digits, rounding=rounding).divide(
                Decimal(bound.numerator), Decimal(bound.denominator)
            )
        )

    return Interval(
        convert(value.lower, ROUND_FLOOR), convert(value.upper, ROUND_CEILING)
    )


def powers(x, y, digits):
    if y.lower == y.upper and y.lower.denominator == 1:
        n = int(y.lower)
        if n == 0:
            return ONE
        bits = max(
            abs(v.numerator).bit_length() + v.denominator.bit_length()
            for v in (x.lower, x.upper)
        )
        if abs(n) > 256 or abs(n) * bits > 32_768:
            problem("UNVERIFIED", "integer power exceeds the exact arithmetic budget")
        if n < 0:
            return div(ONE, powers(x, P(-n), digits))
        if n % 2 == 0:
            x = absolute(x)
        return Interval(x.lower**n, x.upper**n)
    if x == ZERO and y.lower > 0:
        return ZERO
    if x.upper < 0 and y.lower == y.upper and y.lower.denominator != 1:
        problem("DOMAIN_ERROR", "negative base requires an integer exponent")
    if x == ZERO and y.upper < 0:
        problem("DOMAIN_ERROR", "zero to a negative power")
    if x.lower == 0 and y.lower > 0:
        return Interval(0, (y * log(P(x.upper), digits)).exp(digits).upper)
    if x.lower <= 0:
        problem("DOMAIN_UNCERTAIN", "power crosses the real domain boundary")
    return (y * log(x, digits)).exp(digits)


POINT = frozenset(
    """
identity neg + - * / safe_div div ^ pow exp log log1p log2 log10 sqrt abs sign min max
ifelse threshold gt ge lt le eq ne > >= < <= == != not and or isnan isfinite nan_to_num
relu clip floor ceil round sigmoid zscore_fixed sinh cosh tanh sin cos cbrt softplus sign_amplitude signed_log box_cox yeo_johnson bin_equal_width
""".split()
)
DISCRETE = frozenset(
    "threshold gt ge lt le eq ne > >= < <= == != not and or isnan isfinite sign floor ceil ts_rank ts_percentile ts_streak ts_run_length ts_time_since_high ts_time_since_low lead_lag_best_lag ma_cross_up ma_cross_down ma_bull_stack false_breakout_up false_breakout_down bearish_divergence bullish_divergence vol_squeeze bin_equal_width cross_above cross_below ts_count_if ts_bin cs_rank cs_pct".split()
)


def point_op(op, args, digits):
    if op == "identity":
        return args[0]
    if op == "ifelse":
        a = args[0]
        target = args[1] if nonzero(values_of([a])[0]) else args[2]
        return Cell(
            target.bound,
            latest([a, target]),
            target.state,
            target.reason,
            target.discrete,
        )
    if op in {"isnan", "isfinite", "nan_to_num"}:
        # Missing inputs are the only known NaN here. Propagate unknown or
        # invalid arithmetic instead of treating it as ordinary missingness.
        x = args[0]
        if x.bound is None and x.state not in MISSING:
            return x
        if op == "nan_to_num":
            target = (
                x if x.bound is not None else (args[1] if len(args) > 1 else Cell(ZERO))
            )
            return Cell(target.bound, latest([x, target]), target.state, target.reason)
        return Cell(
            P(int((x.bound is None) == (op == "isnan"))), x.ready, discrete=True
        )
    xs = values_of(args)
    a = xs[0]
    b = xs[1] if len(xs) > 1 else None
    if op == "+":
        out = a + b
    elif op == "-":
        out = a - b
    elif op == "*":
        out = a * b
    elif op in {"/", "safe_div", "div"}:
        out = div(a, b)
    elif op == "neg":
        out = ZERO - a
    elif op in {"^", "pow"}:
        out = powers(a, b, digits)
    elif op == "sqrt":
        out = sqrt(a, digits)
    elif op in {"log", "log1p", "log2", "log10"}:
        out = log(a + ONE if op == "log1p" else a, digits)
        if op in {"log2", "log10"}:
            out = out / P(2 if op == "log2" else 10).ln(digits)
    elif op == "exp":
        out = a.exp(digits)
    elif op == "abs":
        out = absolute(a)
    elif op in {"min", "max", "relu"}:
        out = extreme((a, ZERO if op == "relu" else b), op != "min")
    elif op == "clip":
        out = extreme([extreme([a, b], True), xs[2]], False)
    elif op in {
        "gt",
        ">",
        "lt",
        "<",
        "ge",
        ">=",
        "le",
        "<=",
        "eq",
        "==",
        "ne",
        "!=",
        "threshold",
    }:
        if op in {"gt", ">", "threshold"}:
            value = less(b, a)
        elif op in {"lt", "<"}:
            value = less(a, b)
        elif op in {"ge", ">="}:
            value = not less(a, b)
        elif op in {"le", "<="}:
            value = not less(b, a)
        else:
            value = equal(a, b) == (op in {"eq", "=="})
        out = P(int(value))
    elif op in {"and", "or", "not"}:
        av = nonzero(a)
        bv = nonzero(b) if b is not None else False
        out = P(
            int((av and bv) if op == "and" else (av or bv) if op == "or" else not av)
        )
    elif op == "sign":
        out = P(int(less(ZERO, a)) - int(less(a, ZERO)))
    elif op in {"round", "floor", "ceil"}:
        from math import ceil

        if op == "round":
            n = point(b) if b is not None else 0
            if n != int(n) or abs(n) > 308:
                problem(
                    "UNVERIFIED",
                    "round reference requires an integer decimal scale within 308 places",
                )
            scale = Fraction(10) ** int(n)

            def transform(v):
                return (
                    (1 if v >= 0 else -1)
                    * floor(abs(v * scale) + Fraction(1, 2))
                    / scale
                )
        else:
            transform = floor if op == "floor" else ceil
        lo, hi = transform(a.lower), transform(a.upper)
        if lo != hi:
            problem("THRESHOLD_UNCERTAIN", "rounding interval spans different bins")
        out = P(lo)
    elif op == "sigmoid":
        out = div(ONE, ONE + (ZERO - a).exp(digits))
    elif op in {"sin", "cos"}:
        from .certification_special import trigonometric

        out = trigonometric(op, a, digits)
    elif op in {"sinh", "cosh", "tanh"}:
        e, f = a.exp(digits), (ZERO - a).exp(digits)
        out = (
            (e - f) / P(2)
            if op == "sinh"
            else (e + f) / P(2)
            if op == "cosh"
            else div(e - f, e + f)
        )
    elif op in {"cbrt", "sign_amplitude", "signed_log"}:
        exponent = P(Fraction(1, 3)) if op == "cbrt" else b
        if op == "sign_amplitude" and exponent.lower <= 0:
            problem(
                "DOMAIN_ERROR" if exponent.upper <= 0 else "DOMAIN_UNCERTAIN",
                "amplitude exponent must be positive",
            )

        def signed_at(x):
            magnitude = absolute(P(x))
            result = (
                log(ONE + magnitude, digits)
                if op == "signed_log"
                else powers(magnitude, exponent, digits)
            )
            return ZERO - result if x < 0 else result

        left, right = signed_at(a.lower), signed_at(a.upper)
        out = Interval(left.lower, right.upper)
    elif op == "softplus":

        def sp(x):
            positive = max(0, x)
            return P(positive) + log(ONE + P(-abs(x)).exp(digits), digits)

        out = Interval(sp(a.lower).lower, sp(a.upper).upper)
    elif op in {"box_cox", "yeo_johnson"}:
        exponent = point(b)
        if op == "box_cox":
            ln = log(a, digits)
            out = ln if exponent == 0 else div((b * ln).exp(digits) - ONE, b)
        else:

            def yeo(x):
                shift = ONE + P(abs(x))
                lam = exponent if x >= 0 else 2 - exponent
                value = (
                    log(shift, digits)
                    if not lam
                    else div(powers(shift, P(lam), digits) - ONE, P(lam))
                )
                return value if x >= 0 else ZERO - value

            out = Interval(yeo(a.lower).lower, yeo(a.upper).upper)
    elif op == "bin_equal_width":
        lo, hi, k = xs[1:]
        width = point(k)
        if width.denominator != 1 or width < 2 or not less(lo, hi):
            problem("INPUT_ERROR", "bin requires hi > lo and an integer count >= 2")
        size = int(width)
        position = div((a - lo) * k, hi - lo)
        lower, upper = (
            max(0, min(size - 1, floor(t))) for t in (position.lower, position.upper)
        )
        if lower != upper:
            problem("THRESHOLD_UNCERTAIN", "value spans bin boundaries")
        out = P(lower)
    elif op == "zscore_fixed":
        if xs[2].lower <= 0:
            problem("INPUT_ERROR", "sigma must be positive")
        out = div(a - b, xs[2])
    else:
        problem("UNVERIFIED", f"no pointwise kernel for {op}")
    return Cell(
        compact(out, digits), latest(args), discrete=op in DISCRETE or op == "round"
    )


def attempt(fn, dependencies):
    try:
        return fn()
    except ReferenceIssue as exc:
        return Cell(ready=latest(dependencies), state=exc.state, reason=exc.reason)
    except PrecisionUnverified as exc:
        return Cell(ready=latest(dependencies), state="UNVERIFIED", reason=str(exc))
    except (ArithmeticError, ValueError) as exc:
        return Cell(ready=latest(dependencies), state="UNVERIFIED", reason=str(exc))


WINDOW = frozenset(
    """
sma ts_mean ts_sum ts_min ts_max ts_range ts_variance ts_std ts_zscore ts_demean
ts_deviation ts_deviation_pct ts_rank ts_percentile ts_quantile ts_median ts_skew ts_kurt ts_jump_fraction
ts_range_position ts_dist_high_pct ts_dist_low_pct ts_cv ts_win_rate ts_time_since_high ts_time_since_low ts_normal_score
rolling_corr rolling_rank_corr price_volume_corr price_oi_corr
ts_mad ts_mean_abs_dev ts_robust_z ts_drawdown ts_max_drawdown ts_slope ts_r2 ts_slope_pct ts_trend ts_cycle
ts_residual wma ts_highpass ts_lowpass ts_autocorr rolling_cov rolling_beta rolling_alpha rolling_resid conditional_corr
ts_cvar ts_hist_var ts_tail_contrib ts_upside_std ts_downside_std ts_mean_if ts_sum_if ts_count_if ts_bin ts_var
ts_minmax orthogonality_resid winsorize_ts winsorize_mad_ts
""".split()
)
LAGS = frozenset(
    "delay diff pct_change roc returns total_return yoy diff2 yoy_of_yoy cal_lag cal_diff cal_pct_change cal_yoy cagr oi_change oi_pct_change momentum mom_accel".split()
)
DIRECTIONS = frozenset(
    "ts_streak ts_run_length ts_direction_consistency ts_up_ratio ts_down_ratio".split()
)
SMOOTH = frozenset("ema ewma ema_halflife ts_kalman ts_holt ts_seasonal_adjust".split())
LEAD = frozenset("lead_lag_best_lag lead_lag_best_corr".split())
MATRIX = frozenset("ts_hp_trend ts_hp_cycle cs_resid2 pca_score".split())
NORMAL = frozenset("norm_cdf normal_score probit".split())
CROSS = frozenset(
    "cs_rank_corr cs_rank cs_mean cs_sum cs_min cs_max cs_std cs_demean cs_zscore cs_resid2 cs_median cs_range cs_quantile cs_pct cs_dispersion cs_iqr cs_high_low_spread cs_concentration cs_breadth cs_top_contribution cs_tail_contribution cs_group_demean cs_group_zscore cs_industry_neutral cs_resid winsorize_cs winsorize_mad_cs".split()
)
TECH = frozenset(
    """
true_range atr atr_sma rsi rsi_sma cmo stoch_k stoch_d williams_r cci keltner_mid keltner_upper keltner_lower
obv ad_line cmf mfi vwap_rolling macd_line macd_signal macd_hist ma_cross_up ma_cross_down ma_bull_stack
trix tsi breakout_up breakout_down false_breakout_up false_breakout_down bearish_divergence bullish_divergence
adx plus_di minus_di aroon_up aroon_down hist_vol parkinson_vol garman_klass_vol vol_squeeze
boll_mid boll_std boll_upper boll_lower boll_bandwidth boll_percent_b volume_oscillator donchian_high donchian_low donchian_mid donchian_position
""".split()
)
COMBINE = frozenset("weighted_sum sum_multi mean_multi".split())
MULTI_WINDOW = frozenset(
    "ma_diff ma_ratio ts_vol_of_vol corr_change cross_above cross_below mean_z".split()
)


def control_for(op):
    if op in POINT or op in COMBINE:
        return (
            "branch" if op in {"ifelse", "threshold"} or op in DISCRETE else "pointwise"
        )
    if op in NORMAL:
        return "approximation" if op == "norm_cdf" else "iteration"
    if op in CROSS:
        return "cross_section"
    if op in LAGS or op in LEAD:
        return "time_index"
    if op in WINDOW or op in DIRECTIONS or op in MULTI_WINDOW:
        return "window"
    if op in SMOOTH:
        return "recurrence"
    if op in MATRIX:
        return "matrix"
    if op in TECH:
        return "indicator"
    return None


def controls_for(op):
    phase = control_for(op)
    if op in {"symbol", "constant"}:
        return [op]
    if phase is None:
        return []
    rules = [phase]
    if phase in {"cross_section", "window", "indicator", "recurrence", "matrix"}:
        rules.append("time_index")
    if op in {"isnan", "isfinite", "nan_to_num"}:
        rules.append("missing")
    if op in {
        "round",
        "floor",
        "ceil",
        "ts_bin",
        "bin_equal_width",
        "ts_rank",
        "ts_percentile",
        "ts_quantile",
        "ts_var",
        "ts_cvar",
        "ts_hist_var",
        "ts_tail_contrib",
        "ts_normal_score",
        "ts_median",
        "rolling_rank_corr",
        "cs_rank",
        "cs_pct",
        "cs_rank_corr",
        "cs_quantile",
        "cs_iqr",
        "aroon_up",
        "aroon_down",
        "lead_lag_best_lag",
        "lead_lag_best_corr",
    } or op.startswith("winsorize"):
        rules.append("discrete_selection")
    if op in {"pca_score", "ts_normal_score"}:
        rules.append("iteration")
    if op in {
        "atr",
        "rsi",
        "keltner_mid",
        "keltner_upper",
        "keltner_lower",
        "obv",
        "ad_line",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "trix",
        "tsi",
        "adx",
        "plus_di",
        "minus_di",
        "vol_squeeze",
    }:
        rules.append("recurrence")
    return rules


class ReferenceGraph:
    def __init__(self, columns, dates, digits, budget, trace_limit=0):
        self.columns, self.dates, self.digits, self.budget = (
            columns,
            dates,
            digits,
            budget,
        )
        self.length = len(dates)
        self.steps = 0
        self.normal_cache = {}
        self.normal_inverse_cache = {}
        self.trace_limit = trace_limit
        self.primitive_trace = []
        self.trace_truncated = False
        self._traced_intervals = {}
        self.active_node = None
        self.active_dependencies = []

    def _trace(self, op, inputs, result):
        if len(self.primitive_trace) >= self.trace_limit:
            self.trace_truncated = True
            return
        ix = len(self.primitive_trace)
        self.primitive_trace.append(
            {
                "id": ix,
                "dsl_node": self.active_node,
                "op": op,
                "dsl_dependencies": self.active_dependencies,
                "primitive_dependencies": [
                    self._traced_intervals[id(i)][0]
                    if id(i) in self._traced_intervals
                    else None
                    for i in inputs
                ],
                "input_intervals": [[str(i.lower), str(i.upper)] for i in inputs],
                "reference": [str(result.lower), str(result.upper)],
            }
        )
        # Retain the actual objects until the trace ends, preventing reuse of IDs.
        self._traced_intervals[id(result)] = (ix, result)

    def spend(self, work=1):
        self.steps += work
        if self.steps > self.budget:
            raise ReferenceIssue("UNVERIFIED", "reference work budget exhausted")

    def cell(self, deps, fn, discrete=False):
        self.spend()
        return attempt(
            lambda: Cell(
                compact(fn(values_of(deps)), self.digits),
                latest(deps),
                discrete=discrete,
            ),
            deps,
        )

    def evaluate(self, plan):
        if not self.trace_limit:
            return self._evaluate(plan)
        with observe_intervals(self._trace):
            return self._evaluate(plan)

    def _evaluate(self, plan):
        computed = []
        for node in plan["nodes"]:
            self.spend()
            op = node["op"]
            reference_route = node.get("reference")
            self.active_node = node["id"]
            self.active_dependencies = node["args"]
            args = [computed[i] for i in node["args"]]
            if node.get("parameters"):
                validate_parameter_contract(op, args, node["parameters"])
            if op == "constant":
                from .certification_inputs import decimal_fraction

                res = Cell(P(decimal_fraction(node["literal"])))
            elif op == "symbol":
                res = self.columns[node["symbol"]]
            elif reference_route == "point" or reference_route is None and op in POINT:

                def apply(cells):
                    self.spend()
                    return attempt(lambda: point_op(op, cells, self.digits), cells)

                res = amap(apply, args)
            elif reference_route == "normal" or reference_route is None and op in NORMAL:
                from .certification_special import normal_value

                res = amap(
                    lambda cells: self.cell(
                        cells, lambda v: normal_value(self, op, v[0])
                    ),
                    args,
                )
            elif op in {"pca_score", "mean_z"}:
                params = args[:1]
                res = self.series(op, args[1:] + params, len(args) - 1)
            elif reference_route == "combine" or reference_route is None and op in COMBINE:
                res = self.combine(op, args)
            elif reference_route == "cross_section" or reference_route is None and op in CROSS:
                res = self.cross_section(op, args)
            elif (
                reference_route == "series"
                or reference_route is None and (
                    op in WINDOW or op in LAGS or op in DIRECTIONS or op in SMOOTH
                    or op in LEAD or op in TECH or op in MATRIX or op in MULTI_WINDOW
                )
            ):
                res = self.series(op, args)
            else:
                res = Cell(
                    state="UNVERIFIED", reason=f"no independent reference for {op}"
                )
            computed.append(res)
        return computed

    def combine(self, op, args):
        if op == "weighted_sum":
            if len(args) % 2:
                problem("INPUT_ERROR", "weighted_sum needs value/weight pairs")
            for weight in args[1::2]:
                parameter(weight)
            return amap(
                lambda cells: self.cell(
                    cells, lambda xs: total(a * b for a, b in zip(xs[::2], xs[1::2]))
                ),
                args,
            )
        return amap(
            lambda cells: self.cell(cells, avg if op == "mean_multi" else total), args
        )

    def series(self, op, args, arity=None):
        arity = arity if arity is not None else SERIES_INPUTS.get(op, 1)
        inputs = [rows(x, self.length) for x in args[:arity]]
        panels = [x for x in inputs if x and isinstance(x[0], list)]
        params = args[arity:]
        if not panels:
            result = self.series_column(op, inputs, params)
        else:
            n = len(panels[0][0])
            evaluated = [
                self.series_column(
                    op,
                    [[r[j] if isinstance(r, list) else r for r in x] for x in inputs],
                    params,
                )
                for j in range(n)
            ]
            result = [list(row) for row in zip(*evaluated)]
        if any(isinstance(p, Cell) and p.ready is not None for p in params):
            from dataclasses import replace

            return amap(
                lambda cells: replace(cells[0], ready=latest([cells[0], *params])),
                [result],
            )
        return result

    def series_column(self, op, inputs, params):
        from .certification_series import evaluate_series

        return evaluate_series(self, op, inputs, params)

    def cross_section(self, op, args):
        from .certification_series import evaluate_cross_section

        return evaluate_cross_section(self, op, args)


SERIES_INPUTS = {
    name: 2
    for name in """
rolling_corr rolling_rank_corr price_volume_corr price_oi_corr lead_lag_best_lag lead_lag_best_corr
obv bearish_divergence bullish_divergence parkinson_vol rolling_cov rolling_beta rolling_alpha rolling_resid orthogonality_resid ts_mean_if ts_sum_if corr_change cross_above cross_below donchian_mid
""".split()
}
SERIES_INPUTS.update(
    {
        name: 3
        for name in """
true_range atr atr_sma stoch_k stoch_d williams_r cci keltner_mid keltner_upper keltner_lower
adx plus_di minus_di vol_squeeze conditional_corr donchian_position
""".split()
    }
)
SERIES_INPUTS.update(
    {name: 4 for name in "ad_line cmf mfi vwap_rolling garman_klass_vol".split()}
)
