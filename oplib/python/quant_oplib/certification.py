"""Precision certification toolkit: per-base-operator error tables and
step-by-step cumulative-error traces for a computation.

Candidate values are evaluated by the Node/mathjs-compatible quant-oplib
engine; reference values are computed independently in Python with exact
Fraction arithmetic and mpmath high-precision intervals.
"""
from __future__ import annotations
import csv, json, math, sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np

from .precision_controls import (
    exact_fraction, mp_ref_point, ref_interval_math, judge_interval, threshold_decision,
    budget, STATUS_PASS, STATUS_PRECISION_FAIL, STATUS_UNVERIFIED,
    STATUS_THRESHOLD_FLIP, STATUS_THRESHOLD_UNCERTAIN,
)

mp.mp.dps = 80

# ---------------------------------------------------------------------------
# Base (39) operator error certification
# ---------------------------------------------------------------------------
# Each case uses decimal string literals so reference arithmetic can preserve the
# original decimal representation exactly. Candidate input columns are parsed to
# binary64 before being sent to the Node engine (as production does).
BASE_CASES = {
    'abs': [('abs(x)', {'x': ['-2.5', '0', '3.75']})],
    'sign': [('sign(x)', {'x': ['-2.5', '0', '3.75']})],
    'floor': [('floor(x)', {'x': ['1.3', '-1.3', '2']})],
    'ceil': [('ceil(x)', {'x': ['1.3', '-1.3', '2']})],
    'round': [('round(x, 2)', {'x': ['2.345', '-2.345', '1.005']}, [None, '2'])],
    'exp': [('exp(x)', {'x': ['0.7', '-1.2', '0.001']})],
    'log': [('log(x)', {'x': ['2.5', '0.1', '9.0']})],
    'log10': [('log10(x)', {'x': ['2.5', '0.1', '100']})],
    'log2': [('log2(x)', {'x': ['2.5', '0.1', '8']})],
    'log1p': [('log1p(x)', {'x': ['1e-12', '0.1', '9.0']})],
    'sqrt': [('sqrt(x)', {'x': ['2.5', '0', '1e-300']})],
    'cbrt': [('cbrt(x)', {'x': ['8', '-27', '2']})],
    'tanh': [('tanh(x)', {'x': ['0.8', '-1.2', '0.001']})],
    'sinh': [('sinh(x)', {'x': ['0.8', '-1.2', '0.001']})],
    'cosh': [('cosh(x)', {'x': ['0.8', '-1.2', '0.001']})],
    'sigmoid': [('sigmoid(x)', {'x': ['0.8', '-1.2', '10']})],
    'relu': [('relu(x)', {'x': ['-1.2', '0', '2.3']})],
    'softplus': [('softplus(x)', {'x': ['0.8', '-1.2', '35']})],
    'clip': [('clip(x, -1, 1)', {'x': ['-2.5', '0.3', '2.5']}, [None, '-1', '1'])],
    'pow': [('pow(x, y)', {'x': ['2.5', '0', '2'], 'y': ['1.3', '0', '3']})],
    'min': [('min(x, y)', {'x': ['1.2', '-2', '3'], 'y': ['0.7', '4', '3']})],
    'max': [('max(x, y)', {'x': ['1.2', '-2', '3'], 'y': ['0.7', '4', '3']})],
    'div': [('div(x, y)', {'x': ['1.2', '-2', '0'], 'y': ['0.7', '4', '5']})],
    'safe_div': [('safe_div(x, y)', {'x': ['1.2', '-2', '0'], 'y': ['0.7', '4', '5']})],
    'gt': [('gt(x, y)', {'x': ['1.2', '3', '3'], 'y': ['0.7', '3', '4']})],
    'ge': [('ge(x, y)', {'x': ['1.2', '3', '3'], 'y': ['0.7', '3', '4']})],
    'lt': [('lt(x, y)', {'x': ['1.2', '3', '3'], 'y': ['0.7', '3', '4']})],
    'le': [('le(x, y)', {'x': ['1.2', '3', '3'], 'y': ['0.7', '3', '4']})],
    'eq': [('eq(x, y)', {'x': ['1.2', '3', '3'], 'y': ['0.7', '3', '4']})],
    'ne': [('ne(x, y)', {'x': ['1.2', '3', '3'], 'y': ['0.7', '3', '4']})],
    'ifelse': [('ifelse(c, x, y)', {'c': ['1', '0', '1'], 'x': ['1.2', '-2', '3'], 'y': ['0.7', '4', '3']})],
    'and': [('and(x, y)', {'x': ['1', '0', '2'], 'y': ['1', '1', '0']})],
    'or': [('or(x, y)', {'x': ['1', '0', '2'], 'y': ['1', '1', '0']})],
    'not': [('not(x)', {'x': ['1', '0', '2']})],
    'isnan': [('isnan(x)', {'x': ['1', None, '-2']})],
    'isfinite': [('isfinite(x)', {'x': ['1', None, '-2']})],
    'nan_to_num': [('nan_to_num(x, 5)', {'x': ['1', None, '-2']}, [None, '5'])],
    'threshold': [('threshold(x, 0)', {'x': ['-1', '0', '0.0001']}, [None, '0'])],
    'sign_amplitude': [('sign_amplitude(x, 0.5)', {'x': ['4', '-9', '0']}, [None, '0.5'])],
}


def _ref_scalar(op: str, args: list):
    """Exact/high-precision reference for one scalar of a base operator.

    Returns (status, lo, hi, ref_kind).  For non-finite reference cases returns
    ('NaN', None, None, 'nan') when the mathematically expected result is NaN.
    """
    fs = [None if a is None else exact_fraction(a) for a in args]
    # NaN-preserving operators first
    if op in ('isnan', 'isfinite', 'nan_to_num'):
        x = fs[0]
        if op == 'isnan':
            return ('exact', Fraction(1) if x is None else Fraction(0), Fraction(1) if x is None else Fraction(0), 'exact')
        if op == 'isfinite':
            return ('exact', Fraction(0) if x is None else Fraction(1), Fraction(0) if x is None else Fraction(1), 'exact')
        if x is None:
            v = exact_fraction(args[1]) if len(args) > 1 else Fraction(0)
            return ('exact', v, v, 'exact')
        return ('exact', x, x, 'exact')
    if any(a is None for a in fs):
        return ('nan', None, None, 'nan')
    x = fs[0]
    if op in ('abs', 'sign', 'floor', 'ceil', 'relu', 'logical'):
        pass
    if op == 'abs':
        v = abs(x); return ('exact', v, v, 'exact')
    if op == 'sign':
        v = Fraction(1) if x > 0 else (Fraction(-1) if x < 0 else Fraction(0)); return ('exact', v, v, 'exact')
    if op == 'floor':
        v = Fraction(math.floor(x)); return ('exact', v, v, 'exact')
    if op == 'ceil':
        v = Fraction(math.ceil(x)); return ('exact', v, v, 'exact')
    if op == 'relu':
        v = max(Fraction(0), x); return ('exact', v, v, 'exact')
    if op == 'round':
        n = int(mp.mpf(args[1])) if len(args) > 1 else 0
        p = Fraction(10) ** n
        z = x * p
        # Round half away from zero (decimal mathematical reference).
        sgn = -1 if z < 0 else 1
        v = Fraction(sgn * math.floor(abs(z) + Fraction(1, 2)), 1) / p
        return ('exact', v, v, 'exact')
    if op == 'min':
        v = min(x, fs[1]); return ('exact', v, v, 'exact')
    if op == 'max':
        v = max(x, fs[1]); return ('exact', v, v, 'exact')
    if op in ('div', 'safe_div'):
        if fs[1] == 0: return ('nan', None, None, 'nan')
        v = x / fs[1]; return ('exact', v, v, 'exact')
    if op == 'pow':
        if x == 0 and fs[1] < 0: return ('nan', None, None, 'nan')
        if x < 0 and fs[1].denominator != 1: return ('nan', None, None, 'nan')
        if fs[1].denominator == 1:
            v = x ** int(fs[1]); return ('exact', v, v, 'exact')
        r = ref_interval_math('pow', fs)
        return ('interval', *r, 'mp') if r else ('nan', None, None, 'nan')
    if op == 'sign_amplitude':
        p = fs[1]
        if p <= 0: return ('nan', None, None, 'nan')
        if x == 0: return ('exact', Fraction(0), Fraction(0), 'exact')
        r = ref_interval_math('sign_amplitude', fs)
        return ('interval', *r, 'mp') if r else ('nan', None, None, 'nan')
    if op in ('clip',):
        lo, hi = fs[1], fs[2]
        v = min(hi, max(lo, x)); return ('exact', v, v, 'exact')
    if op in ('gt', 'ge', 'lt', 'le', 'eq', 'ne'):
        y = fs[1]
        v = {'gt': x > y, 'ge': x >= y, 'lt': x < y, 'le': x <= y, 'eq': x == y, 'ne': x != y}[op]
        fv = Fraction(1) if v else Fraction(0)
        return ('exact', fv, fv, 'exact')
    if op in ('and', 'or'):
        a, b = x != 0, fs[1] != 0
        v = (a and b) if op == 'and' else (a or b)
        fv = Fraction(1) if v else Fraction(0)
        return ('exact', fv, fv, 'exact')
    if op == 'not':
        v = Fraction(1) if x == 0 else Fraction(0)
        return ('exact', v, v, 'exact')
    if op == 'ifelse':
        cond = fs[0]
        v = fs[1] if cond != 0 else fs[2]
        return ('exact', v, v, 'exact')
    if op == 'threshold':
        th = fs[1]
        v = Fraction(1) if x > th else Fraction(0)
        return ('exact', v, v, 'exact')
    # Transcendental operators -> mpmath 80-digit reference intervals
    mpop = {'log': 'ln', 'ln': 'ln'}.get(op, op)
    r = ref_interval_math(mpop, fs)
    if r is None:
        return ('nan', None, None, 'nan')
    return ('interval', *r, 'mp')


def certify_base_operators(atol=1e-12, rtol=1e-10):
    """Evaluate every base operator through the Node engine and compare with
    independent Python reference arithmetic/intervals."""
    import quant_oplib as q
    rows = []
    for op, cases in BASE_CASES.items():
        max_ae = 0.0; max_re = 0.0; max_B = 0.0; statuses = []; worst_status = STATUS_PASS
        n = 0; details = []
        for case in cases:
            expr, cols = case[0], case[1]
            const_override = case[2] if len(case) > 2 else None
            keys = list(cols.keys())
            T = len(cols[keys[0]])
            cand_cols = {}
            for k, vals in cols.items():
                cand_cols[k] = [float(v) if v is not None else float('nan') for v in vals]
            res = q.evaluate_formula(expr, cand_cols)
            cand = np.asarray(res['values_array'], dtype=float)
            for i in range(T):
                if const_override is not None:
                    ci = 0; args = []
                    for spec in const_override:
                        if spec is None:
                            args.append(cols[keys[ci]][i]); ci += 1
                        else:
                            # all override values here are per-row strings
                            args.append(spec[i] if isinstance(spec, (list, tuple)) else spec)
                else:
                    args = [cols[k][i] for k in keys]
                rs = _ref_scalar(op, args)
                kind = rs[0]
                if kind == 'nan':
                    c = float(cand[i])
                    st = STATUS_PASS if math.isnan(c) else STATUS_PRECISION_FAIL
                    ae = 0.0 if math.isnan(c) else None; re_ = None; B = None
                    lo_s = hi_s = 'NaN'
                else:
                    _, lo, hi, rkind = rs
                    if rkind == 'exact':
                        lo_f, hi_f = float(lo), float(hi)
                        lo_s, hi_s = str(lo), str(hi)
                        if math.isnan(cand[i]):
                            st = STATUS_PRECISION_FAIL; ae = None; re_ = None; B = None
                        else:
                            ae = abs(float(cand[i]) - lo_f)
                            re_ = ae / abs(lo_f) if lo_f != 0 else None
                            B = budget(lo_f, atol, rtol)
                            st = STATUS_PASS if ae <= B else STATUS_PRECISION_FAIL
                    else:
                        lo_f, hi_f = float(lo), float(hi)
                        lo_s, hi_s = mp.nstr(lo, 30), mp.nstr(hi, 30)
                        st, e_max, e_min, B = judge_interval(cand[i], lo_f, hi_f, atol, rtol)
                        ae = e_max
                        denom = max(abs(lo_f), abs(hi_f))
                        re_ = (e_max / denom) if denom > atol else None
                n += 1
                statuses.append(st)
                if ae is not None: max_ae = max(max_ae, ae)
                if re_ is not None: max_re = max(max_re, re_)
                if B is not None: max_B = max(max_B, B)
                if st != STATUS_PASS: worst_status = st if worst_status == STATUS_PASS else worst_status
                if len(details) < 6:
                    details.append({'expr': expr, 'args': args, 'candidate': float(cand[i]),
                                    'ref_lo': lo_s, 'ref_hi': hi_s, 'abs_error': ae,
                                    'rel_error': re_, 'budget': B, 'status': st})
        rows.append({
            'operator': op, 'cases': n, 'worst_status': worst_status,
            'max_abs_error': max_ae, 'max_rel_error': max_re, 'max_budget': max_B,
            'atol': atol, 'rtol': rtol, 'details': details,
        })
    return rows


# ---------------------------------------------------------------------------
# I039 step-by-step cumulative-error trace
# ---------------------------------------------------------------------------
def _dec(x: float) -> str:
    return format(Decimal(str(x)), 'f')


def trace_i039_steps(monthly_csv: str | Path, atol=1e-12, rtol=1e-10, max_rows=None):
    """Trace raw monthly ratio -> daily PIT copy -> diff -> threshold with
    per-step candidate value, reference interval, local error and cumulative bound.

    Source decimal literals (bills/debt) are preserved as Fractions for the
    reference track; candidate arithmetic is binary64 in the same order as the
    Node engine (ratio -> PIT hold -> subtract -> threshold).
    """
    mp.mp.dps = 80
    monthly_csv = Path(monthly_csv)
    with open(monthly_csv, newline='', encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    out = []
    prev_state = None
    for idx, r in enumerate(rows):
        if max_rows is not None and len(out) >= max_rows * 4:
            break
        obs_date = r['指标日期（月末）']
        bills_s = r['短期国债余额_十亿美元']
        debt_s = r['国债总额_十亿美元']
        first_trade = r['首个可用交易日']
        included = r['是否进入样本（截至2026-11-26）']
        # exact references
        bills_f = exact_fraction(bills_s); debt_f = exact_fraction(debt_s)
        ref_ratio = bills_f / debt_f * 100
        # candidate binary64, exactly as the Java/JS number path
        cand_ratio = float(bills_s) / float(debt_s) * 100.0
        ref_ratio_f = float(ref_ratio)
        e1_exact = abs(Fraction.from_float(cand_ratio) - ref_ratio)
        ae1 = float(e1_exact)
        re1 = float(e1_exact / abs(ref_ratio)) if ref_ratio != 0 else None
        B1 = budget(ref_ratio_f, atol, rtol)
        st1 = STATUS_PASS if ae1 <= B1 else STATUS_PRECISION_FAIL
        E1 = ae1
        out.append(dict(step=1, step_name='原始比值计算', obs_date=obs_date, trade_date=first_trade,
                        expression='I039 = 短期国债余额 / 国债总额 × 100', input1=bills_s, input2=debt_s,
                        candidate=cand_ratio, ref_lo=str(ref_ratio), ref_hi=str(ref_ratio),
                        local_error=ae1, error_budget=B1, cumulative_error_bound=E1, status=st1, included=included))
        # Step 2: daily PIT copy; binary64 value unchanged (no arithmetic, no new rounding).
        out.append(dict(step=2, step_name='日频PIT阶梯保持', obs_date=obs_date, trade_date=first_trade,
                        expression='对齐到首个可用交易日，无算术运算', input1=bills_s, input2=debt_s,
                        candidate=cand_ratio, ref_lo=str(ref_ratio), ref_hi=str(ref_ratio),
                        local_error=0.0, error_budget=B1, cumulative_error_bound=E1, status=STATUS_PASS, included=included))
        if prev_state is None:
            E3 = E1
            out.append(dict(step=3, step_name='一阶差分 diff(I039,1)', obs_date=obs_date, trade_date=first_trade,
                            expression='I039(t) - I039(t-1)', input1=bills_s, input2='首条观测',
                            candidate=float('nan'), ref_lo='NaN', ref_hi='NaN', local_error=0.0,
                            error_budget=None, cumulative_error_bound=E3, status=STATUS_PASS, included=included))
            out.append(dict(step=4, step_name='阈值 threshold(diff,0)', obs_date=obs_date, trade_date=first_trade,
                            expression='diff > 0 ? 1 : 0', input1='NaN', input2='0',
                            candidate=float('nan'), ref_lo='NaN', ref_hi='NaN', local_error=0.0,
                            error_budget=None, cumulative_error_bound=E3, status=STATUS_PASS, included=included))
            prev_state = dict(ref_ratio=ref_ratio, cand_ratio=cand_ratio, E1=E1)
            continue
        ref_diff = ref_ratio - prev_state['ref_ratio']
        cand_diff = cand_ratio - prev_state['cand_ratio']
        ref_diff_f = float(ref_diff)
        e3_exact = abs(Fraction.from_float(cand_diff) - ref_diff)
        ae_local = float(e3_exact)
        rho = 0.5 * math.ulp(cand_diff) if math.isfinite(cand_diff) and cand_diff != 0 else 5e-324
        # Conservative propagation: two input ratio errors + one local rounding bound.
        E3 = E1 + prev_state['E1'] + rho
        st3 = STATUS_PASS if ae_local <= E3 + 1e-30 else STATUS_PRECISION_FAIL
        out.append(dict(step=3, step_name='一阶差分 diff(I039,1)', obs_date=obs_date, trade_date=first_trade,
                        expression='I039(t) - I039(t-1)', input1=str(ref_ratio), input2=str(prev_state['ref_ratio']),
                        candidate=cand_diff, ref_lo=str(ref_diff), ref_hi=str(ref_diff),
                        local_error=ae_local, error_budget=budget(ref_diff_f, atol, rtol),
                        cumulative_error_bound=E3, status=st3, included=included))
        # Step 4: threshold decision against reference interval expanded by cumulative bound
        lo_diff = ref_diff - Fraction(E3)
        hi_diff = ref_diff + Fraction(E3)
        cand_sig = 1 if cand_diff > 0 else 0
        if lo_diff > 0:
            expected = 1; st4 = STATUS_PASS if cand_sig == 1 else STATUS_THRESHOLD_FLIP
        elif hi_diff <= 0:
            expected = 0; st4 = STATUS_PASS if cand_sig == 0 else STATUS_THRESHOLD_FLIP
        else:
            expected = None; st4 = STATUS_THRESHOLD_UNCERTAIN
        out.append(dict(step=4, step_name='阈值 threshold(diff,0)', obs_date=obs_date, trade_date=first_trade,
                        expression='diff > 0 ? 1 : 0', input1=str(ref_diff), input2='0',
                        candidate=cand_sig, ref_lo=str(lo_diff), ref_hi=str(hi_diff),
                        local_error=0.0, error_budget=budget(0.0, atol, rtol),
                        cumulative_error_bound=E3, status=st4, included=included))
        prev_state = dict(ref_ratio=ref_ratio, cand_ratio=cand_ratio, E1=E1)
    return out


def save_certification_outputs(out_dir: str | Path, monthly_csv: str | Path | None = None, atol=1e-12, rtol=1e-10):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    base_rows = certify_base_operators(atol, rtol)
    (out_dir / 'base_operator_precision.json').write_text(json.dumps(base_rows, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    with open(out_dir / 'base_operator_precision.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['operator', 'cases', 'worst_status', 'max_abs_error', 'max_rel_error', 'max_budget', 'atol', 'rtol'])
        for r in base_rows:
            w.writerow([r['operator'], r['cases'], r['worst_status'], r['max_abs_error'], r['max_rel_error'], r['max_budget'], r['atol'], r['rtol']])
    trace = []
    if monthly_csv and Path(monthly_csv).exists():
        trace = trace_i039_steps(monthly_csv, atol, rtol)
        (out_dir / 'trace_I039_steps.json').write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        with open(out_dir / 'trace_I039_steps.csv', 'w', newline='', encoding='utf-8') as fh:
            keys = ['step','step_name','obs_date','trade_date','expression','input1','input2','candidate','ref_lo','ref_hi','local_error','error_budget','cumulative_error_bound','status','included']
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            for x in trace: w.writerow({k: x.get(k) for k in keys})
    return base_rows, trace
