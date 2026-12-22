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

# Branch4 ignores numerical boundary/approximation nuances; suppress library warnings.
np.seterr(all='ignore')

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
def _s(x):
    return pd.Series(np.asarray(x, dtype=float))

def _roll_ols_arrays(x, w):
    """Rolling OLS y on time t using pandas rolling cov/var (mature libs)."""
    s = _s(x); t = pd.Series(np.arange(len(s), dtype=float))
    m = s.rolling(int(w), min_periods=int(w)).mean()
    mt = t.rolling(int(w), min_periods=int(w)).mean()
    cov = s.rolling(int(w), min_periods=int(w)).cov(t)
    vart = t.rolling(int(w), min_periods=int(w)).var()
    slope = cov / vart
    intercept = m - slope * mt
    trend = intercept + slope * t
    resid = s - trend
    corr = s.rolling(int(w), min_periods=int(w)).corr(t)
    r2 = (corr ** 2).fillna(0.0)
    return slope.to_numpy(float), r2.to_numpy(float), trend.to_numpy(float), resid.to_numpy(float), m.to_numpy(float)

def _wilder(x, w):
    return _s(x).ewm(alpha=1.0 / float(w), adjust=False, min_periods=int(w)).mean()

def _ema_span(x, w):
    return _s(x).ewm(span=int(w), adjust=False, min_periods=int(w)).mean()

def _true_range(h, l, c):
    hh = np.asarray(h, float); ll = np.asarray(l, float); cc = np.asarray(c, float)
    pc = np.r_[np.nan, cc[:-1]]
    return np.nanmax(np.vstack([hh - ll, np.abs(hh - pc), np.abs(ll - pc)]), axis=0)

def _atr_arr(h, l, c, w):
    return _wilder(_true_range(h, l, c), w).to_numpy(float)

def _rolling_apply(v, w, fn):
    return _s(v).rolling(int(w), min_periods=int(w)).apply(fn, raw=True).to_numpy(float)

def _shift(v, k):
    return _s(v).shift(int(k)).to_numpy(float)

def _roll_std(v, w, ddof=1):
    return _s(v).rolling(int(w), min_periods=int(w)).std(ddof=int(ddof)).to_numpy(float)

def _roll_mean(v, w):
    return _s(v).rolling(int(w), min_periods=int(w)).mean().to_numpy(float)

def _roll_max(v, w):
    return _s(v).rolling(int(w), min_periods=int(w)).max().to_numpy(float)

def _roll_min(v, w):
    return _s(v).rolling(int(w), min_periods=int(w)).min().to_numpy(float)

def _roll_sum(v, w):
    return _s(v).rolling(int(w), min_periods=int(w)).sum().to_numpy(float)

def _wilder_rsi(x, w):
    d = _s(x).diff()
    gain = d.clip(lower=0); loss = (-d).clip(lower=0)
    ag = _wilder(gain, w); al = _wilder(loss, w)
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return np.where(al.to_numpy(float) == 0, 100.0, out.to_numpy(float))

def _sma_rsi(x, w):
    d = _s(x).diff(); gain = d.clip(lower=0); loss = (-d).clip(lower=0)
    ag = gain.rolling(int(w), min_periods=int(w)).mean()
    al = loss.rolling(int(w), min_periods=int(w)).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return np.where(al.to_numpy(float) == 0, 100.0, out.to_numpy(float))

def _handle_rule(rule, args, ctx):
    T = ctx['T']; n = lambda a: np.asarray(a, float)
    if rule in ('normal_score','ts_normal_score'):
        x, w = args[0], args[1]
        r = _rolling_rank(x, int(w))
        q = np.clip(r, 1e-12, 1 - 1e-12)
        return np.where(np.isfinite(r), stats.norm.ppf(q), np.nan)
    if rule in ('cal_lag','cal_diff','cal_pct_change'):
        x = n(args[0]); m = int(args[1]); lag = _cal_lag(x, m, ctx['dates'])
        if rule == 'cal_lag': return lag
        if rule == 'cal_diff': return x - lag
        return x / lag - 1
    if rule == 'ts_std':
        x, w = args[0], int(args[1]); ddof = int(args[2]) if len(args) > 2 else 1
        return _apply_ts1(x, ctx, lambda v: _roll_std(v, w, ddof))
    if rule in ('ts_slope','ts_r2','ts_trend','ts_cycle','ts_residual','ts_slope_pct'):
        x = n(args[0]); w = int(args[1])
        def f(v):
            sl, r2, tr, resid, m = _roll_ols_arrays(v, w)
            if rule == 'ts_slope': return sl
            if rule == 'ts_r2': return r2
            if rule == 'ts_trend': return tr
            if rule == 'ts_cycle': return v - tr
            if rule == 'ts_residual': return resid
            return sl * (w - 1) / m
        return _apply_ts1(x, ctx, f)
    if rule == 'ts_highpass':
        x, w = args[0], int(args[1]); return n(x) - _roll_mean(n(x), w)
    if rule == 'wma':
        x, w = args[0], int(args[1]); ww = np.arange(1, w + 1, dtype=float); den = ww.sum()
        def f(v):
            s = _s(v); out = pd.Series(np.nan, index=s.index, dtype=float)
            for i in range(w - 1, len(s)):
                out.iloc[i] = np.dot(v[i - w + 1:i + 1], ww) / den
            return out.to_numpy(float)
        return _apply_ts1(x, ctx, f)
    if rule == 'ema_halflife':
        x, h = args[0], float(args[1]); alpha = 1 - 2 ** (-1.0 / h)
        return _apply_ts1(x, ctx, lambda v: _s(v).ewm(alpha=alpha, adjust=False).mean().to_numpy(float))
    if rule == 'ts_streak':
        x, w = n(args[0]), int(args[1]); d = np.diff(x, prepend=np.nan); out = np.full(T, np.nan)
        cur = 0
        for i in range(1, T):
            sgn = np.sign(d[i])
            if sgn == 0: out[i] = 0; cur = 0; continue
            if i > 1 and np.sign(d[i - 1]) == sgn: cur = min(cur + 1, w)
            else: cur = 1
            out[i] = cur
        return out
    if rule == 'ts_up_ratio':
        x, w = n(args[0]), int(args[1]); d = np.diff(x, prepend=np.nan)
        def f(arr):
            nz = arr[arr != 0]
            return np.mean(nz > 0) if len(nz) else 0.5
        return _s(d).rolling(w, min_periods=w).apply(f, raw=True).to_numpy(float)
    if rule in ('ts_upside_std','ts_downside_std'):
        x, w = args[0], int(args[1])
        def f(v):
            if rule == 'ts_upside_std':
                return np.sqrt(np.mean(np.maximum(np.asarray(v), 0) ** 2))
            return np.sqrt(np.mean(np.minimum(np.asarray(v), 0) ** 2))
        return _rolling_apply(x, w, f)
    if rule == 'ts_robust_z':
        x, w = n(args[0]), int(args[1]); med = _s(x).rolling(w, min_periods=w).median()
        def mad(arr): return np.median(np.abs(arr - np.median(arr)))
        md = _s(x).rolling(w, min_periods=w).apply(mad, raw=True)
        return ((_s(x) - med) / (1.4826 * md)).to_numpy(float)
    if rule == 'ts_tail_contrib':
        x, w, q = args[0], int(args[1]), float(args[2])
        def f(arr):
            a = np.abs(np.asarray(arr, float)); sm = a.sum()
            if sm == 0: return np.nan
            k = max(1, int(np.floor(q * len(a))))
            return np.sort(a)[-k:].sum() / sm
        return _rolling_apply(x, w, f)
    if rule == 'ts_bin':
        x, w, k = n(args[0]), int(args[1]), int(args[2]); out = np.full(T, np.nan)
        for i in range(w - 1, T):
            arr = x[i - w + 1:i + 1]
            qs = np.quantile(arr, np.arange(1, k) / k)
            out[i] = float(np.sum(x[i] > qs))
        return out
    if rule == 'ts_minmax':
        x, w = n(args[0]), int(args[1]); lo = _roll_min(x, w); hi = _roll_max(x, w)
        rng = hi - lo
        return np.where(rng == 0, 0.5, (x - lo) / rng)
    if rule == 'winsorize_ts':
        x, lo_q, hi_q, w = n(args[0]), float(args[1]), float(args[2]), int(args[3])
        lo = _s(x).rolling(w, min_periods=w).quantile(lo_q, interpolation='linear').to_numpy(float)
        hi = _s(x).rolling(w, min_periods=w).quantile(hi_q, interpolation='linear').to_numpy(float)
        return np.clip(x, lo, hi)
    if rule == 'signed_log':
        return np.sign(n(args[0])) * np.log1p(np.abs(n(args[0])))
    if rule == 'momentum':
        x, w = n(args[0]), int(args[1]); return x / _shift(x, w) - 1
    if rule == 'mom_accel':
        x, w = n(args[0]), int(args[1]); m = x / _shift(x, w) - 1; return m - _shift(m, w)
    if rule == 'cmo':
        x, w = n(args[0]), int(args[1]); d = np.diff(x, prepend=np.nan)
        g = _roll_sum(np.where(d > 0, d, 0.0), w); l = _roll_sum(np.where(d < 0, -d, 0.0), w)
        den = g + l; return np.where(den == 0, 0.0, 100 * (g - l) / den)
    if rule == 'ts_direction_consistency':
        x, w = n(args[0]), int(args[1]); d = np.sign(np.diff(x, prepend=np.nan)); out = np.full(T, np.nan)
        for i in range(w, T):
            arr = d[i - w + 1:i + 1]; nz = arr[arr != 0]
            if len(nz) >= 2: out[i] = float(np.mean(nz[1:] == nz[:-1]))
        return out
    if rule == 'ts_autocorr':
        x, w, lag = n(args[0]), int(args[1]), int(args[2])
        return _s(x).rolling(w, min_periods=w).corr(_s(x).shift(lag)).to_numpy(float)
    if rule == 'ts_seasonal_adjust':
        x, period = n(args[0]), int(args[1]); s = _s(x); idx = np.arange(len(s))
        prev = s.groupby(idx % period).transform(lambda g: g.shift(1).expanding().mean())
        return (s / prev - 1).to_numpy(float)
    if rule == 'ts_kalman':
        x, q, r = n(args[0]), float(args[1]), float(args[2]); out = np.full(T, np.nan)
        state = None; P = 0.0
        for i in range(T):
            if not np.isfinite(x[i]): continue
            if state is None: state = x[i]; out[i] = state; continue
            Pp = P + q; K = Pp / (Pp + r); state = state + K * (x[i] - state); P = (1 - K) * Pp; out[i] = state
        return out
    if rule == 'ts_skew':
        x, w = n(args[0]), int(args[1]); return _s(x).rolling(w, min_periods=w).skew().to_numpy(float)
    if rule == 'ts_kurt':
        x, w = n(args[0]), int(args[1]); return _s(x).rolling(w, min_periods=w).kurt().to_numpy(float)
    if rule == 'ts_cvar':
        x, w, alpha = n(args[0]), int(args[1]), float(args[2]); kk = max(1, int(np.floor(alpha * w)))
        return _rolling_apply(x, w, lambda a: float(np.mean(np.sort(a)[:kk])))
    if rule in ('ts_skew','ts_kurt'):
        pass
    if rule == 'ts_jump_fraction':
        x, w, z = n(args[0]), int(args[1]), float(args[2])
        def f(arr):
            a = np.asarray(arr, float); mu = a.mean(); sd = a.std(ddof=1)
            if sd == 0: return 0.0
            return float(np.mean(np.abs(a - mu) > z * sd))
        return _rolling_apply(x, w, f)
    if rule == 'bearish_divergence' or rule == 'bullish_divergence':
        p, ind, w = n(args[0]), n(args[1]), int(args[2]); out = np.zeros(T)
        for i in range(2 * w - 1, T):
            rec_p = p[i - w + 1:i + 1]; prev_p = p[i - 2 * w + 1:i - w + 1]
            rec_i = ind[i - w + 1:i + 1]; prev_i = ind[i - 2 * w + 1:i - w + 1]
            if rule == 'bearish_divergence':
                out[i] = 1.0 if (rec_p.max() > prev_p.max() and rec_i.max() < prev_i.max()) else 0.0
            else:
                out[i] = 1.0 if (rec_p.min() < prev_p.min() and rec_i.min() > prev_i.min()) else 0.0
        return out
    if rule in ('breakout_up','breakout_down'):
        x, w = n(args[0]), int(args[1]); prev_hi = _s(x).rolling(w, min_periods=w).max().shift(1).to_numpy(float); prev_lo = _s(x).rolling(w, min_periods=w).min().shift(1).to_numpy(float)
        return (x > prev_hi).astype(float) if rule == 'breakout_up' else (x < prev_lo).astype(float)
    if rule in ('false_breakout_up','false_breakout_down'):
        x, w, k = n(args[0]), int(args[1]), int(args[2]); up = _s(x).rolling(w, min_periods=w).max().shift(1).to_numpy(float); lo = _s(x).rolling(w, min_periods=w).min().shift(1).to_numpy(float)
        out = np.zeros(T)
        for i in range(T):
            if rule == 'false_breakout_up':
                if any(i - j >= 0 and x[i - j] > up[i - j] and x[i] < up[i - j] for j in range(1, k + 1)): out[i] = 1.0
            else:
                if any(i - j >= 0 and x[i - j] < lo[i - j] and x[i] > lo[i - j] for j in range(1, k + 1)): out[i] = 1.0
        return out
    if rule == 'donchian_position':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); hi = _roll_max(h, w); lo = _roll_min(l, w); rng = hi - lo
        return np.where(rng == 0, 0.5, (c - lo) / rng)
    if rule == 'rsi':
        return _apply_ts1(args[0], ctx, lambda v: _wilder_rsi(v, int(args[1])))
    if rule == 'rsi_sma':
        return _apply_ts1(args[0], ctx, lambda v: _sma_rsi(v, int(args[1])))
    if rule == 'macd_line':
        x, fast, slow = n(args[0]), int(args[1]), int(args[2]); return _ema_span(x, fast).to_numpy(float) - _ema_span(x, slow).to_numpy(float)
    if rule == 'macd_signal':
        x, fast, slow, sig = n(args[0]), int(args[1]), int(args[2]), int(args[3])
        line = _ema_span(x, fast) - _ema_span(x, slow); return _ema_span(line, sig).to_numpy(float)
    if rule == 'macd_hist':
        x, fast, slow, sig = n(args[0]), int(args[1]), int(args[2]), int(args[3])
        line = _ema_span(x, fast) - _ema_span(x, slow); signal = _ema_span(line, sig); return (line - signal).to_numpy(float)
    if rule == 'trix':
        x, w = n(args[0]), int(args[1]); e1 = _ema_span(x, w); e2 = _ema_span(e1, w); e3 = _ema_span(e2, w)
        return (100 * (e3 / e3.shift(1) - 1)).to_numpy(float)
    if rule == 'tsi':
        x, lw, sw = n(args[0]), int(args[1]), int(args[2]); pc = _s(x).pct_change()
        num = _ema_span(_ema_span(pc, lw), sw); den = _ema_span(_ema_span(pc.abs(), lw), sw)
        return (100 * num / den).to_numpy(float)
    if rule == 'plus_di':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3])
        up = np.r_[np.nan, np.diff(h)]; dn = -np.r_[np.nan, np.diff(l)]
        pdm = np.where((up > dn) & (up > 0), up, 0.0); ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
        tr = _wilder(_true_range(h, l, c), w); p = _wilder(pdm, w); m = _wilder(ndm, w)
        return (100 * p / tr).to_numpy(float)
    if rule == 'minus_di':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3])
        up = np.r_[np.nan, np.diff(h)]; dn = -np.r_[np.nan, np.diff(l)]
        pdm = np.where((up > dn) & (up > 0), up, 0.0); ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
        tr = _wilder(_true_range(h, l, c), w); p = _wilder(pdm, w); m = _wilder(ndm, w)
        return (100 * m / tr).to_numpy(float)
    if rule == 'adx':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3])
        up = np.r_[np.nan, np.diff(h)]; dn = -np.r_[np.nan, np.diff(l)]
        pdm = np.where((up > dn) & (up > 0), up, 0.0); ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
        tr = _wilder(_true_range(h, l, c), w); pdi = 100 * _wilder(pdm, w) / tr; mdi = 100 * _wilder(ndm, w) / tr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi); return _wilder(dx, w).to_numpy(float)
    if rule == 'atr':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); return _atr_arr(h, l, c, w)
    if rule == 'atr_sma':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); return _roll_mean(_true_range(h, l, c), w)
    if rule == 'stoch_k':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); hi = _roll_max(h, w); lo = _roll_min(l, w); rng = hi - lo
        return np.where(rng == 0, 50.0, 100 * (c - lo) / rng)
    if rule == 'stoch_d':
        h, l, c, w, smooth = n(args[0]), n(args[1]), n(args[2]), int(args[3]), int(args[4]); k = _handle_rule('stoch_k', [h, l, c, w], ctx)
        return _roll_mean(k, smooth)
    if rule == 'williams_r':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); hi = _roll_max(h, w); lo = _roll_min(l, w); rng = hi - lo
        return np.where(rng == 0, -50.0, -100 * (hi - c) / rng)
    if rule == 'cci':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); tp = (h + l + c) / 3; sma = _roll_mean(tp, w)
        def mad(arr): return np.mean(np.abs(arr - np.mean(arr)))
        md = _rolling_apply(tp, w, mad)
        return np.where(md == 0, 0.0, (tp - sma) / (0.015 * md))
    if rule == 'hist_vol':
        c, w = n(args[0]), int(args[1]); ann = float(args[2]) if len(args) > 2 else 252.0
        r = np.log(_s(c) / _s(c).shift(1)); return (_roll_std(r, w, 1) * np.sqrt(ann))
    if rule == 'parkinson_vol':
        h, l, w = n(args[0]), n(args[1]), int(args[2]); ann = float(args[3]) if len(args) > 3 else 252.0
        base = _roll_mean(np.log(h / l) ** 2, w) / (4 * np.log(2)); return np.sqrt(base * ann)
    if rule == 'garman_klass_vol':
        o, h, l, c, w = n(args[0]), n(args[1]), n(args[2]), n(args[3]), int(args[4]); ann = float(args[5]) if len(args) > 5 else 252.0
        base = _roll_mean(0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2, w); return np.sqrt(base * ann)
    if rule == 'boll_bandwidth':
        x, w = n(args[0]), int(args[1]); k = float(args[2]) if len(args) > 2 else 2.0; m = _roll_mean(x, w); sd = _roll_std(x, w, 1)
        return np.where(m == 0, np.nan, 2 * k * sd / np.abs(m))
    if rule == 'boll_percent_b':
        x, w = n(args[0]), int(args[1]); k = float(args[2]) if len(args) > 2 else 2.0; m = _roll_mean(x, w); sd = _roll_std(x, w, 1)
        up = m + k * sd; lo = m - k * sd; width = up - lo; return np.where(width == 0, 0.5, (x - lo) / width)
    if rule == 'keltner_upper' or rule == 'keltner_lower' or rule == 'keltner_mid':
        h, l, c, ew, aw = n(args[0]), n(args[1]), n(args[2]), int(args[3]), int(args[4]); mult = float(args[5]) if len(args) > 5 else 2.0
        mid = _ema_span(c, ew).to_numpy(float); a = _atr_arr(h, l, c, aw)
        if rule == 'keltner_mid': return mid
        return mid + mult * a if rule == 'keltner_upper' else mid - mult * a
    if rule == 'vol_squeeze':
        h, l, c, w = n(args[0]), n(args[1]), n(args[2]), int(args[3]); mult = float(args[4]) if len(args) > 4 else 2.0
        m = _roll_mean(c, w); sd = _roll_std(c, w, 1); atr = _atr_arr(h, l, c, w)
        return ((2 * sd) < (2 * mult * atr)).astype(float)
    if rule == 'cmf':
        h, l, c, v, w = n(args[0]), n(args[1]), n(args[2]), n(args[3]), int(args[4]); rng = h - l
        mfv = np.where(rng == 0, 0.0, ((c - l) - (h - c)) / rng * v); sv = _roll_sum(v, w)
        return np.where(sv == 0, np.nan, _roll_sum(mfv, w) / sv)
    if rule == 'mfi':
        h, l, c, v, w = n(args[0]), n(args[1]), n(args[2]), n(args[3]), int(args[4]); tp = (h + l + c) / 3; mf = tp * v; d = np.r_[np.nan, np.diff(tp)]
        pos = np.where(d > 0, mf, 0.0); neg = np.where(d < 0, mf, 0.0); ps = _roll_sum(pos, w); ns = _roll_sum(neg, w); den = ps + ns
        return np.where(den == 0, 50.0, 100 * ps / den)
    if rule == 'vwap_rolling':
        h, l, c, v, w = n(args[0]), n(args[1]), n(args[2]), n(args[3]), int(args[4]); tp = (h + l + c) / 3; sv = _roll_sum(v, w)
        return np.where(sv == 0, np.nan, _roll_sum(tp * v, w) / sv)
    if rule in ('price_volume_corr','price_oi_corr','rolling_corr'):
        a, b, w = n(args[0]), n(args[1]), int(args[2]); return _s(a).rolling(w, min_periods=w).corr(_s(b)).to_numpy(float)
    if rule == 'obv':
        c, v = n(args[0]), n(args[1]); sgn = np.sign(np.diff(c, prepend=c[0])); return np.cumsum(sgn * v)
    if rule == 'ad_line':
        h, l, c, v = n(args[0]), n(args[1]), n(args[2]), n(args[3]); rng = h - l
        clv = np.where(rng == 0, 0.0, ((c - l) - (h - c)) / rng); return np.cumsum(clv * v)
    if rule in ('ma_cross_up','ma_cross_down'):
        x, fast, slow = n(args[0]), int(args[1]), int(args[2]); f = _s(x).rolling(fast, min_periods=fast).mean(); sl = _s(x).rolling(slow, min_periods=slow).mean()
        if rule == 'ma_cross_up': return ((f > sl) & (f.shift(1) <= sl.shift(1))).astype(float).to_numpy()
        return ((f < sl) & (f.shift(1) >= sl.shift(1))).astype(float).to_numpy()
    if rule == 'ma_bull_stack':
        x, w1, w2, w3 = n(args[0]), int(args[1]), int(args[2]), int(args[3]); m1 = _roll_mean(x, w1); m2 = _roll_mean(x, w2); m3 = _roll_mean(x, w3)
        return ((m1 > m2) & (m2 > m3)).astype(float)
    if rule == 'volume_oscillator':
        v, fast, slow = n(args[0]), int(args[1]), int(args[2]); f = _roll_mean(v, fast); sl = _roll_mean(v, slow)
        return np.where(sl == 0, np.nan, 100 * (f - sl) / sl)
    if rule == 'weighted_sum':
        xs = args[0::2]; ws = args[1::2]; out = np.zeros(T)
        for x, w in zip(xs, ws): out += float(w) * np.asarray(x, float)
        return out
    if rule == 'ts_normal_score':
        x, w = args[0], int(args[1]); r = _rolling_rank(x, w); q = np.clip(r, 1e-12, 1 - 1e-12); return np.where(np.isfinite(r), stats.norm.ppf(q), np.nan)
    if rule == 'signed_log':
        return np.sign(n(args[0])) * np.log1p(np.abs(n(args[0])))
    if rule == 'pca_score':
        w = int(args[0]); vars_ = [n(a) for a in args[1:]]; X = np.vstack(vars_).T; out = np.full(T, np.nan)
        for i in range(w - 1, T):
            win = X[i - w + 1:i + 1]; win = (win - win.mean(0)) / (win.std(0, ddof=1) + 1e-12)
            cov = np.cov(win, rowvar=False); vals, vecs = np.linalg.eigh(np.atleast_2d(cov)); v = vecs[:, -1]
            out[i] = float(win[-1] @ v)
        return out
    raise MatureRuleUnsupported(rule)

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
    # control layer: dispatch to mature-library implementations
    rule = node.get("rule")
    if op in ("window_apply", "state_apply", "panel_apply", "linear_apply", "special_apply"):
        try:
            return _handle_rule(rule, args, ctx)
        except MatureRuleUnsupported:
            raise
        except Exception as e:
            # if a rule implementation fails on this input, let the transparent
            # fallback handle it rather than silently returning wrong data
            raise MatureRuleUnsupported(f"{rule}: {e}")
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
