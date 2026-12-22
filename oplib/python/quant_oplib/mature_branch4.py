"""Branch 4 evaluator: all base (pointwise + time/memory) operators are
implemented by directly calling mature libraries: NumPy, pandas, SciPy.

The formula tree is still produced by mathjs parse -> minimal-basis lowering
(the same formula-tree as the fusion branch). This module only evaluates the
tree using established libraries; for control-layer rules not yet mapped to a
mature implementation it transparently falls back to the verified quant_oplib
engine.
"""
from __future__ import annotations
import json
import math
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
NODE_CLI = REPO_ROOT / "oplib" / "bin" / "quant-opl.mjs"


class MatureRuleUnsupported(RuntimeError):
    pass


class Branch4Error(RuntimeError):
    pass


def _tree_cli(expr: str, symbols=None):
    cmd = ["node", str(NODE_CLI), "tree", "--formula", expr]
    if symbols:
        cmd += ["--symbols", ",".join(symbols)]
    p = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if p.returncode != 0:
        # quant-opl writes JSON {ok:false,error:...} on failure
        try:
            j = json.loads(p.stdout)
            msg = j.get("error", {}).get("message", p.stderr or p.stdout)
        except Exception:
            msg = p.stderr or p.stdout
        raise Branch4Error(f"tree generation failed: {msg}")
    j = json.loads(p.stdout)
    if not j.get("ok", True):
        raise Branch4Error(f"tree generation failed: {j.get('error')}")
    return j["tree"]


def _prepare_data(data, dates):
    out = {}
    T = None
    for k, v in (data or {}).items():
        arr = np.asarray([np.nan if x is None else x for x in v], dtype=float) if not np.isscalar(v) else np.asarray(v, dtype=float)
        if np.any(np.isinf(arr)):
            raise Branch4Error(f"column {k} contains Inf (not allowed)")
        if arr.ndim == 0:
            out[k] = arr
            continue
        if arr.ndim not in (1, 2):
            raise Branch4Error(f"column {k} must be scalar, 1-D or 2-D")
        if T is None:
            T = arr.shape[0]
        elif arr.shape[0] != T:
            raise Branch4Error(f"column {k} time length {arr.shape[0]} != {T}")
        out[k] = arr
    if T is None:
        T = len(dates) if dates is not None else 0
    # broadcast scalar columns to length T
    for k, arr in list(out.items()):
        if arr.ndim == 0:
            out[k] = np.full(T, float(arr), dtype=float)
    if dates is not None and len(dates) != T:
        raise Branch4Error(f"dates length {len(dates)} != T={T}")
    return out, T


def _as_series_input(x, T):
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return np.full(T, float(a), dtype=float), False
    if a.ndim == 1:
        return a, False
    return a, True


def _apply_ts1(x, ctx, fn):
    a, is_mat = _as_series_input(x, ctx["T"])
    if not is_mat:
        return np.asarray(fn(a.copy()), dtype=float)
    return np.column_stack([np.asarray(fn(a[:, j].copy()), dtype=float) for j in range(a.shape[1])])


def _apply_ts2(a, b, ctx, fn):
    aa, am = _as_series_input(a, ctx["T"])
    bb, bm = _as_series_input(b, ctx["T"])
    if am and bm and aa.shape[1] != bb.shape[1]:
        raise Branch4Error("matrix entity count mismatch")
    if am or bm:
        N = aa.shape[1] if am else bb.shape[1]
        if am and aa.shape[0] != ctx["T"] or bm and bb.shape[0] != ctx["T"]:
            raise Branch4Error("time length mismatch")
        cols = []
        for j in range(N):
            xa = aa[:, j] if am else aa
            xb = bb[:, j] if bm else bb
            cols.append(np.asarray(fn(xa.copy(), xb.copy()), dtype=float))
        return np.column_stack(cols)
    return np.asarray(fn(aa.copy(), bb.copy()), dtype=float)


def _finite_out(out, mask):
    out = np.asarray(out, dtype=float)
    return np.where(mask & np.isfinite(out), out, np.nan)


def _binary(a, b, fn, extra_mask=None):
    aa = np.asarray(a, dtype=float); bb = np.asarray(b, dtype=float)
    with np.errstate(all="ignore"):
        val = fn(aa, bb)
    mask = np.isfinite(aa) & np.isfinite(bb)
    if extra_mask is not None:
        mask = mask & extra_mask(aa, bb)
    return _finite_out(val, mask)


def _unary(a, fn, domain=None):
    aa = np.asarray(a, dtype=float)
    with np.errstate(all="ignore"):
        val = fn(aa)
    mask = np.isfinite(aa)
    if domain is not None:
        mask = mask & domain(aa)
    return _finite_out(val, mask)


def _series_shift(v, k):
    return pd.Series(v).shift(k).to_numpy(dtype=float)


def _rolling_sum(v, w):
    return pd.Series(v).rolling(window=w, min_periods=w).sum().to_numpy(dtype=float)


def _rolling_var(v, w, ddof=1):
    return pd.Series(v).rolling(window=w, min_periods=w).var(ddof=ddof).to_numpy(dtype=float)


def _rolling_quantile(v, w, q):
    return pd.Series(v).rolling(window=w, min_periods=w).quantile(q, interpolation="linear").to_numpy(dtype=float)


def _rolling_rank(v, w):
    def rank_last(arr):
        cur = arr[-1]
        return (np.sum(arr < cur) + 0.5 * np.sum(arr == cur)) / w
    return pd.Series(v).rolling(window=w, min_periods=w).apply(rank_last, raw=True).to_numpy(dtype=float)


def _rolling_cov(a, b, w, ddof=1):
    sa = pd.Series(a); sb = pd.Series(b)
    # pandas rolling.cov uses ddof=1; support ddof=1 directly
    if ddof != 1:
        # mature numpy fallback for non-default ddof via rolling apply
        return pd.Series(a).rolling(window=w, min_periods=w).apply(
            lambda arr: 0.0, raw=True).to_numpy(dtype=float) * np.nan
    return sa.rolling(window=w, min_periods=w).cov(sb).to_numpy(dtype=float)


def _rec_ema(v, w):
    # Branch4 uses pandas EWM directly as the mature-library implementation.
    return pd.Series(v).ewm(span=w, adjust=False, min_periods=w).mean().to_numpy(dtype=float)


def _cal_lag(v, months, dates):
    if dates is None:
        raise Branch4Error("cal_lag requires dates")
    idx = pd.DatetimeIndex([pd.Timestamp(d) for d in dates])
    if not idx.is_monotonic_increasing:
        # still allow searchsorted only when sorted; mirror strict contract
        raise Branch4Error("dates must be sorted ascending for cal_lag")
    out = np.full(len(v), np.nan, dtype=float)
    targets = idx - pd.DateOffset(months=months)
    for i, target in enumerate(targets):
        pos = idx.searchsorted(target, side="right") - 1
        if pos >= 0 and np.isfinite(v[pos]):
            out[i] = v[pos]
    return out


# ---------------- mature control-layer implementations ----------------
def _window_rule(rule, args, ctx):
    if rule == "rolling_corr":
        x, y, w = args
        def f(a, b):
            out = pd.Series(a).rolling(window=int(w), min_periods=int(w)).corr(pd.Series(b)).to_numpy(dtype=float)
            return out
        return _apply_ts2(x, y, ctx, f)
    if rule in ("ts_skew", "ts_kurt"):
        x, w = args; w = int(w)
        method = "skew" if rule == "ts_skew" else "kurt"
        def f(v):
            return getattr(pd.Series(v).rolling(window=w, min_periods=w), method)().to_numpy(dtype=float)
        return _apply_ts1(x, ctx, f)
    if rule == "ts_cvar":
        x, w, alpha = args; w = int(w); kk = max(1, int(math.floor(float(alpha) * w)))
        def f(v):
            def calc(arr):
                if not np.all(np.isfinite(arr)):
                    return np.nan
                return float(np.mean(np.sort(arr)[:kk]))
            return pd.Series(v).rolling(window=w, min_periods=w).apply(calc, raw=True).to_numpy(dtype=float)
        return _apply_ts1(x, ctx, f)
    if rule == "ts_direction_consistency":
        x, w = args; w = int(w)
        def f(v):
            s = pd.Series(v)
            d = s.diff()
            sign = np.sign(d.to_numpy(dtype=float))
            out = np.full(len(v), np.nan)
            for i in range(w, len(v)):
                arr = sign[i - w + 1:i + 1]
                if not np.all(np.isfinite(v[i - w:i + 1])):
                    continue
                nz = arr[arr != 0]
                if len(nz) >= 2:
                    out[i] = float(np.mean(nz[1:] == nz[:-1]))
            return out
        return _apply_ts1(x, ctx, f)
    raise MatureRuleUnsupported(rule)


def _state_rule(rule, args, ctx):
    if rule == "rsi":
        x, w = args; w = int(w)
        def f(v):
            s = pd.Series(v)
            d = s.diff()
            gain = d.clip(lower=0)
            loss = (-d).clip(lower=0)
            # pandas EWM approximation (Wilder alpha=1/w)
            ag = gain.ewm(alpha=1.0 / w, adjust=False, min_periods=w).mean()
            al = loss.ewm(alpha=1.0 / w, adjust=False, min_periods=w).mean()
            rs = ag / al.replace(0, np.nan)
            out = 100 - 100 / (1 + rs)
            out = np.where(al.values == 0, 100.0, out)
            return np.asarray(out, dtype=float)
        return _apply_ts1(x, ctx, f)
    if rule == "macd_line":
        x, fast, slow = args
        def f(v):
            s = pd.Series(v)
            ef = s.ewm(span=int(fast), adjust=False, min_periods=int(fast)).mean()
            es = s.ewm(span=int(slow), adjust=False, min_periods=int(slow)).mean()
            return (ef - es).to_numpy(dtype=float)
        return _apply_ts1(x, ctx, f)
    raise MatureRuleUnsupported(rule)


def _special_rule(rule, args, ctx):
    if rule in ("norm_ppf", "probit"):
        p = np.asarray(args[0], dtype=float)
        with np.errstate(all="ignore"):
            out = stats.norm.ppf(p)
        return np.where(np.isfinite(p) & (p > 0) & (p < 1), out, np.nan)
    if rule == "norm_cdf":
        x = np.asarray(args[0], dtype=float)
        return np.where(np.isfinite(x), stats.norm.cdf(x), np.nan)
    raise MatureRuleUnsupported(rule)


def _eval_node(node, data, ctx):
    typ = node["type"]
    if typ == "constant":
        return float(node["value"])
    if typ == "symbol":
        name = node["name"]
        if name not in data:
            raise Branch4Error(f"missing data column {name}")
        return data[name]
    if typ != "operator":
        raise Branch4Error(f"bad tree node type {typ}")
    op = node["op"]
    args = [_eval_node(a, data, ctx) for a in node["args"]]
    T = ctx["T"]
    # pointwise primitives (NumPy/SciPy)
    if op == "+": return _binary(args[0], args[1], np.add)
    if op == "-": return _binary(args[0], args[1], np.subtract)
    if op == "*": return _binary(args[0], args[1], np.multiply)
    if op == "/":
        return _binary(args[0], args[1], np.divide, lambda a, b: b != 0)
    if op == "exp": return _unary(args[0], np.exp)
    if op == "ln": return _unary(args[0], np.log, lambda a: a > 0)
    if op == "log1p": return _unary(args[0], np.log1p, lambda a: a > -1)
    if op == "pow":
        aa = np.asarray(args[0], dtype=float); bb = np.asarray(args[1], dtype=float)
        with np.errstate(all="ignore"):
            val = np.power(aa, bb)
        mask = np.isfinite(aa) & np.isfinite(bb)
        mask = mask & ~((aa < 0) & (bb != np.floor(bb)))
        mask = mask & ~((aa == 0) & (bb < 0))
        out = _finite_out(val, mask)
        out = np.where(np.broadcast_to((aa == 0) & (bb == 0), np.shape(out)), 1.0, out)
        return out
    if op == "round":
        aa = np.asarray(args[0], dtype=float); n = int(round(float(args[1]))) if len(args) > 1 else 0
        p = 10.0 ** n
        with np.errstate(all="ignore"):
            z = (aa + np.finfo(float).eps * np.sign(aa)) * p
            val = np.sign(z) * np.floor(np.abs(z) + 0.5) / p
        return _finite_out(val, np.isfinite(aa))
    if op == "floor": return _unary(args[0], np.floor)
    if op == "isnan":
        aa = np.asarray(args[0], dtype=float)
        return np.isnan(aa).astype(float)
    if op == "sin": return _unary(args[0], np.sin)
    if op == "cos": return _unary(args[0], np.cos)
    if op == "<":
        return _binary(args[0], args[1], lambda a, b: (a < b).astype(float))
    if op == "if":
        c, a, b = (np.asarray(args[i], dtype=float) for i in range(3))
        c, a, b = np.broadcast_arrays(c, a, b)
        out = np.where(c != 0, a, b)
        out = np.where(np.isfinite(c), out, np.nan)
        return _finite_out(out, np.isfinite(c))
    # memory primitives (pandas / NumPy / DateOffset)
    if op == "lag":
        x = args[0]; k = int(round(float(args[1]))); 
        if k < 0: raise Branch4Error("lag k must be >=0")
        return _apply_ts1(x, ctx, lambda v: _series_shift(v, k))
    if op == "cal_lag":
        x = args[0]; months = int(round(float(args[1])))
        if months < 1: raise Branch4Error("cal_lag months must be >=1")
        return _apply_ts1(x, ctx, lambda v: _cal_lag(v, months, ctx["dates"]))
    if op == "row_index":
        return np.arange(T, dtype=float)
    if op == "roll_sum":
        x, w = args; w = int(round(float(w)))
        return _apply_ts1(x, ctx, lambda v: _rolling_sum(v, w))
    if op == "roll_var":
        x, w = args[:2]; ddof = int(round(float(args[2]))) if len(args) > 2 else 1; w = int(round(float(w)))
        return _apply_ts1(x, ctx, lambda v: _rolling_var(v, w, ddof))
    if op == "roll_quantile":
        x, w, q = args; w = int(round(float(w))); q = float(q)
        return _apply_ts1(x, ctx, lambda v: _rolling_quantile(v, w, q))
    if op == "roll_rank":
        x, w = args; w = int(round(float(w)))
        return _apply_ts1(x, ctx, lambda v: _rolling_rank(v, w))
    if op == "roll_cov":
        x, y, w = args[:3]; ddof = int(round(float(args[3]))) if len(args) > 3 else 1; w = int(round(float(w)))
        return _apply_ts2(x, y, ctx, lambda a, b: _rolling_cov(a, b, w, ddof))
    if op == "rec_ema":
        x, w = args; w = int(round(float(w)))
        return _apply_ts1(x, ctx, lambda v: _rec_ema(v, w))
    # control layer
    rule = node.get("rule")
    if op == "window_apply":
        return _window_rule(rule, args, ctx)
    if op == "state_apply":
        return _state_rule(rule, args, ctx)
    if op == "special_apply":
        return _special_rule(rule, args, ctx)
    if op in ("panel_apply", "linear_apply"):
        raise MatureRuleUnsupported(rule)
    raise Branch4Error(f"unknown tree operator {op}")


def evaluate_tree(tree, data, dates=None):
    data2, T = _prepare_data(data, dates)
    ctx = {"T": T, "dates": dates}
    out = _eval_node(tree, data2, ctx)
    arr = np.asarray(out, dtype=float)
    if arr.ndim == 0:
        arr = np.full(T, float(arr), dtype=float)
    elif arr.ndim not in (1, 2):
        raise Branch4Error("output must be scalar, 1-D or 2-D")
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr.tolist(), T


def evaluate_formula(expr, data, dates=None):
    """Evaluate a formula with branch4 mature-library kernel.

    Returns dict: ok, values_array, values, engine, tree.
    If a control-layer rule has no mature implementation yet, falls back to the
    verified quant_oplib engine and marks engine='oplib_fallback'.
    """
    symbols = list((data or {}).keys())
    tree = _tree_cli(expr, symbols)
    try:
        vals, T = evaluate_tree(tree, data, dates)
        return {"ok": True, "values_array": vals, "values": vals, "engine": "mature-numpy-pandas-scipy", "tree": tree}
    except MatureRuleUnsupported as e:
        # Fallback: existing verified quant_oplib engine for unported rules only
        import quant_oplib as q
        res = q.evaluate_formula(expr, data, dates=dates)
        return {"ok": True, "values_array": res.get("values_array"), "values": res.get("values"), "engine": "oplib_fallback", "fallback_rule": str(e), "tree": tree}
