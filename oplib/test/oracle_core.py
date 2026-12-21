#!/usr/bin/env python3
"""Independent oracle implementations for quant-oplib operators.
All references are written independently from the JS implementation, using
numpy loops / pandas / scipy definitions that follow the documented semantics.
"""
import json, math, subprocess, sys, os, tempfile
from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OPLIB = os.path.dirname(HERE)
CLI = os.path.join(OPLIB, 'bin', 'quant-opl.mjs')

def make_data(T=300, seed=42):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.012, T)
    close = 100 * np.exp(np.cumsum(ret))
    openp = close * (1 + rng.normal(0, 0.002, T))
    high = np.maximum(close, openp) * (1 + np.abs(rng.normal(0, 0.004, T)))
    low = np.minimum(close, openp) * (1 - np.abs(rng.normal(0, 0.004, T)))
    volume = 1000 + rng.integers(0, 500, T).astype(float)
    oi = 5000 + rng.integers(0, 2000, T).astype(float)
    x = rng.normal(0, 1, T) + 0.02 * np.arange(T)
    y = 0.6 * x + rng.normal(0, 0.5, T)
    z = rng.normal(2, 1.5, T)
    cond = (rng.normal(0, 1, T) > 0).astype(float)
    # dates business days
    d0 = date(2024, 1, 2)
    dates = []
    d = d0
    while len(dates) < T:
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d += timedelta(days=1)
    return {
        'close': close, 'open': openp, 'high': high, 'low': low,
        'volume': volume, 'oi': oi, 'x': x, 'y': y, 'z': z, 'cond': cond, 'dates': dates,
    }

def to_payload(data, formulas):
    cols = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in data.items() if k != 'dates'}
    return {'dates': data['dates'], 'columns': cols, 'formulas': [{'id': i, 'expr': f} for i, f in enumerate(formulas)],
            'options': {'symbols': list(cols.keys())}}

def run_node(payload):
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'payload.json')
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(payload, file)
        p = subprocess.run(['node', CLI, 'eval', '--input', path], text=True, capture_output=True, cwd=OPLIB)
    if p.returncode != 0:
        raise RuntimeError(f'node failed rc={p.returncode}: {p.stdout[:2000]} {p.stderr[:2000]}')
    out = json.loads(p.stdout)
    return out['results']

def arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float)

def rolling(x, w, fn):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    for i in range(w - 1, len(x)):
        win = x[i - w + 1:i + 1]
        if np.isnan(win).any():
            continue
        out[i] = fn(win)
    return out

def q_linear(win, q):
    return np.quantile(win, q, method='linear')

def rank_local(cur, win):
    less = np.sum(win < cur)
    eq = np.sum(win == cur)
    return (less + 0.5 * eq) / len(win)

def ema_strict(x, w):
    x = np.asarray(x, float)
    T = len(x)
    out = np.full(T, np.nan)
    alpha = 2 / (w + 1)
    if T < w or np.isnan(x[:w]).any():
        return out
    prev = np.mean(x[:w])
    out[w - 1] = prev
    for i in range(w, T):
        if np.isnan(x[i]):
            break
        prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out

def ema_leading(x, w):
    x = np.asarray(x, float)
    T = len(x)
    out = np.full(T, np.nan)
    alpha = 2 / (w + 1)
    start = -1
    for i in range(0, T - w + 1):
        if not np.isnan(x[i:i + w]).any():
            start = i; break
    if start < 0:
        return out
    prev = np.mean(x[start:start + w])
    out[start + w - 1] = prev
    for i in range(start + w, T):
        if np.isnan(x[i]):
            break
        prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out

def ema_seed(x, alpha):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    prev = None
    for i, v in enumerate(x):
        if np.isnan(v):
            if prev is not None:
                break
            continue
        if prev is None:
            prev = v
        else:
            prev = alpha * v + (1 - alpha) * prev
        out[i] = prev
    return out

def ols_slope_r2(y, w):
    T = len(y); slope = np.full(T, np.nan); r2 = np.full(T, np.nan); trend = np.full(T, np.nan)
    xs = np.arange(w)
    for i in range(w - 1, T):
        win = y[i - w + 1:i + 1]
        if np.isnan(win).any():
            continue
        xm = xs.mean(); ym = win.mean()
        sxx = np.sum((xs - xm) ** 2); sxy = np.sum((xs - xm) * (win - ym))
        b = sxy / sxx; a = ym - b * xm
        fitted = a + b * xs
        sse = np.sum((win - fitted) ** 2); sst = np.sum((win - ym) ** 2)
        slope[i] = b
        r2[i] = 0.0 if sst == 0 else 1 - sse / sst
        trend[i] = fitted[-1]
    return slope, r2, trend

def hp_trend(x, w, lam):
    x = np.asarray(x, float)
    T = len(x); out = np.full(T, np.nan)
    # dense matrix A = I + lam * D'D for window
    D = np.zeros((w - 2, w))
    for i in range(w - 2):
        D[i, i] = 1; D[i, i + 1] = -2; D[i, i + 2] = 1
    A = np.eye(w) + lam * D.T @ D
    for i in range(w - 1, T):
        win = x[i - w + 1:i + 1]
        if np.isnan(win).any():
            continue
        trend = np.linalg.solve(A, win)
        out[i] = trend[-1]
    return out

def wilder_seed(x, w):
    x = np.asarray(x, float)
    T = len(x); out = np.full(T, np.nan)
    start = -1
    for i in range(0, T - w + 1):
        if not np.isnan(x[i:i + w]).any():
            start = i; break
    if start < 0:
        return out
    prev = x[start:start + w].mean()
    out[start + w - 1] = prev
    for i in range(start + w, T):
        if np.isnan(x[i]):
            break
        prev = (prev * (w - 1) + x[i]) / w
        out[i] = prev
    return out

def tr_ref(h, l, c):
    h, l, c = map(lambda a: np.asarray(a, float), (h, l, c))
    T = len(c); tr = np.full(T, np.nan)
    tr[0] = h[0] - l[0] if not (np.isnan(h[0]) or np.isnan(l[0])) else np.nan
    for i in range(1, T):
        if np.isnan(h[i]) or np.isnan(l[i]) or np.isnan(c[i - 1]):
            continue
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    return tr

def calendar_shift(dstr, months):
    d = date.fromisoformat(dstr)
    total = d.year * 12 + (d.month - 1) + months
    y = total // 12; m = total - y * 12
    # last day of month
    if m == 11:
        last = date(y + 1, 1, 1) - timedelta(days=1)
    else:
        last = date(y, m + 2, 1) - timedelta(days=1)
    return date(y, m + 1, min(d.day, last.day)).isoformat()

def cal_lag_ref(x, dates, months):
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    dates = np.array(dates)
    for i, d in enumerate(dates):
        target = calendar_shift(d, -months)
        idx = np.searchsorted(dates, target, side='right') - 1
        if idx >= 0:
            out[i] = x[idx]
    return out

def build_cases():
    D = make_data()
    x, y, z, c = D['x'], D['y'], D['z'], D['close']
    T = len(x)
    cases = []  # (formula, ref_array)
    # ---------- core ----------
    cases.append(('abs(x)', np.abs(x)))
    cases.append(('sign(x)', np.sign(x)))
    cases.append(('log(close)', np.log(c)))
    cases.append(('sqrt(x)', np.where(x >= 0, np.sqrt(np.maximum(x, 0)), np.nan)))
    cases.append(('abs(x)^0.5', np.abs(x) ** 0.5))
    cases.append(('log1p(x)', np.where(x > -1, np.log1p(np.maximum(x, -1)), np.nan)))
    cases.append(('signed_log(x)', np.sign(x) * np.log1p(np.abs(x))))
    cases.append(('clip(x, -1.5, 1.5)', np.clip(x, -1.5, 1.5)))
    cases.append(('sigmoid(x)', 1 / (1 + np.exp(-x))))
    cases.append(('tanh(x)', np.tanh(x)))
    cases.append(('safe_div(x, close)', x / c))
    cases.append(('ifelse(x > 0, x, -x)', np.where(x > 0, x, -x)))
    cases.append(('sign_amplitude(x, 0.5)', np.sign(x) * np.abs(x) ** 0.5))
    cases.append(('threshold(x, 1.0)', (x > 1.0).astype(float)))
    cases.append(('(x > 0) * (y > 0)', ((x > 0) & (y > 0)).astype(float)))
    cases.append(('floor(x)', np.floor(x)))
    cases.append(('ceil(x)', np.ceil(x)))
    cases.append(('round(x, 2)', np.round(x, 2)))
    cases.append(('log10(close)', np.log10(c)))
    cases.append(('log2(close)', np.log2(c)))
    cases.append(('cbrt(x)', np.cbrt(x)))
    cases.append(('relu(x)', np.maximum(x, 0)))
    cases.append(('softplus(x)', np.log1p(np.exp(np.clip(x, -500, 500)))))
    cases.append(('min(x, y)', np.minimum(x, y)))
    cases.append(('max(x, y)', np.maximum(x, y)))
    cases.append(('isnan(x)', np.where(np.isnan(x), 1.0, 0.0)))
    cases.append(('nan_to_num(x, 0)', np.where(np.isnan(x), 0.0, x)))
    cases.append(('and(x > 0, y > 0)', ((x > 0) & (y > 0)).astype(float)))
    cases.append(('or(x > 0, y > 0)', ((x > 0) | (y > 0)).astype(float)))
    cases.append(('not(x > 0)', (~(x > 0)).astype(float)))
    cases.append(('cross_above(x, y)', np.array([0.0] + [1.0 if (x[i] > y[i] and x[i-1] <= y[i-1]) else 0.0 for i in range(1, T)])))
    cases.append(('cross_below(x, y)', np.array([0.0] + [1.0 if (x[i] < y[i] and x[i-1] >= y[i-1]) else 0.0 for i in range(1, T)])))
    cases.append(('box_cox(close, 0)', np.log(c)))
    lam = 0.3
    cases.append(('box_cox(close, 0.3)', (c ** lam - 1) / lam))
    klam = 0.5
    yj = np.where(x >= 0, (np.power(x + 1, klam) - 1) / klam, -(np.power(1 - x, 2 - klam) - 1) / (2 - klam))
    cases.append(('yeo_johnson(x, 0.5)', yj))
    cases.append(('probit(ts_rank(close, 20))', stats.norm.ppf(np.where(np.isnan(rolling(c, 20, lambda a: rank_local(a[-1], a))), np.nan, rolling(c, 20, lambda a: rank_local(a[-1], a))))))
    cases.append(('norm_cdf(x)', stats.norm.cdf(x)))
    cases.append(('zscore_fixed(x, 1, 2)', (x - 1) / 2))
    cases.append(('bin_equal_width(x, -2, 2, 4)', np.clip(np.floor((x + 2) / 4 * 4), 0, 3)))

    cases.append(('cosh(clip(x, -5, 5))', np.cosh(np.clip(x, -5, 5))))
    cases.append(('sinh(clip(x, -5, 5))', np.sinh(np.clip(x, -5, 5))))
    cases.append(('div(x, close)', x / c))
    cases.append(('ge(x, 0)', (x >= 0).astype(float)))
    cases.append(('gt(x, 0)', (x > 0).astype(float)))
    cases.append(('le(x, 0)', (x <= 0).astype(float)))
    cases.append(('lt(x, 0)', (x < 0).astype(float)))
    cases.append(('ne(x, 0)', (x != 0).astype(float)))
    cases.append(('roc(close, 5)', pd.Series(c).pct_change(5).values))
    cases.append(('ts_var(x, 20, 0.1)', rolling(x, 20, lambda a: np.quantile(a, 0.1, method='linear'))))
    cases.append(('ma_diff(close, 5, 20)', rolling(c, 5, lambda a: a.mean()) - rolling(c, 20, lambda a: a.mean())))
    cases.append(('ma_ratio(close, 5, 20)', rolling(c, 5, lambda a: a.mean()) / rolling(c, 20, lambda a: a.mean())))
    # ---------- basic time evolution ----------
    cases.append(('delay(close, 5)', pd.Series(c).shift(5).values))
    cases.append(('diff(close, 5)', np.r_[np.full(5, np.nan), np.diff(c, n=1)[:0]] if False else np.array([np.nan]*5 + list(np.diff(c, 1)[5:]) )))
    # correct diff lag 5: x_t - x_{t-5}
    d5 = np.full(T, np.nan); d5[5:] = c[5:] - c[:-5]
    cases[-1] = ('diff(close, 5)', d5)
    cases.append(('pct_change(close, 5)', pd.Series(c).pct_change(5).values))
    cases.append(('returns(close)', pd.Series(c).pct_change(1).values))
    d2 = np.full(T, np.nan); d2[10:] = c[10:] - 2 * c[5:-5] + c[:-10]
    cases.append(('diff2(close, 5)', d2))
    cases.append(('yoy(close, 20)', pd.Series(c).pct_change(20).values))
    cases.append(('yoy_of_yoy(close, 20)', pd.Series(c).pct_change(20).pct_change(20).values))
    cagr = np.full(T, np.nan)
    for i in range(20, T):
        cagr[i] = (c[i] / c[i - 20]) ** (252 / 20) - 1
    cases.append(('cagr(close, 20, 252)', cagr))
    cases.append(('total_return(close, 20)', pd.Series(c).pct_change(20).values))
    # rolling stats
    for w in [5, 20]:
        cases.append((f'sma(close, {w})', rolling(c, w, lambda a: a.mean())))
        cases.append((f'ts_mean(close, {w})', rolling(c, w, lambda a: a.mean())))
        cases.append((f'ts_sum(close, {w})', rolling(c, w, lambda a: a.sum())))
        cases.append((f'ts_std(close, {w})', rolling(c, w, lambda a: a.std(ddof=1))))
        cases.append((f'ts_variance(close, {w})', rolling(c, w, lambda a: a.var(ddof=1))))
        cases.append((f'ts_median(close, {w})', rolling(c, w, lambda a: np.median(a))))
        cases.append((f'ts_min(close, {w})', rolling(c, w, lambda a: a.min())))
        cases.append((f'ts_max(close, {w})', rolling(c, w, lambda a: a.max())))
        cases.append((f'ts_range(close, {w})', rolling(c, w, lambda a: a.max() - a.min())))
        cases.append((f'ts_mad(close, {w})', rolling(c, w, lambda a: np.median(np.abs(a - np.median(a))))))
        cases.append((f'ts_mean_abs_dev(close, {w})', rolling(c, w, lambda a: np.mean(np.abs(a - a.mean())))))
        cases.append((f'ts_quantile(close, {w}, 0.3)', rolling(c, w, lambda a: np.quantile(a, 0.3, method='linear'))))
        rank = np.full(T, np.nan)
        for i in range(w - 1, T):
            win = c[i - w + 1:i + 1]
            if np.isnan(win).any(): continue
            rank[i] = rank_local(c[i], win)
        cases.append((f'ts_rank(close, {w})', rank))
        cases.append((f'normal_score(ts_rank(close, {w}))', stats.norm.ppf(rank)))
        cases.append((f'ts_percentile(close, {w})', rank))
        def zref(a, cur):
            s = a.std(ddof=1)
            return (cur - a.mean()) / s if s > 0 else np.nan
        cases.append((f'ts_zscore(close, {w})', rolling(c, w, lambda a: zref(a, a[-1]))))
        def rzref(a, cur):
            med = np.median(a); mad = np.median(np.abs(a - med))
            return (cur - med) / (1.4826 * mad) if mad > 0 else np.nan
        cases.append((f'ts_robust_z(close, {w})', rolling(c, w, lambda a: rzref(a, a[-1]))))
        cases.append((f'ts_deviation(close, {w})', np.array([c[i] - c[i-w+1:i+1].mean() if i >= w-1 else np.nan for i in range(T)])))
        cases.append((f'ts_deviation_pct(close, {w})', np.array([c[i] / c[i-w+1:i+1].mean() - 1 if i >= w-1 else np.nan for i in range(T)])))
        def dd(a, cur):
            mx = a.max()
            return cur / mx - 1 if mx != 0 else np.nan
        cases.append((f'ts_drawdown(close, {w})', rolling(c, w, lambda a: dd(a, a[-1]))))
        def mdd(a):
            peak = -np.inf; m = 0.0
            for v in a:
                peak = max(peak, v); m = min(m, v / peak - 1)
            return m
        cases.append((f'ts_max_drawdown(close, {w})', rolling(c, w, mdd)))
        cases.append((f'ts_range_position(close, {w})', rolling(c, w, lambda a: (a[-1]-a.min())/(a.max()-a.min()) if a.max()>a.min() else 0.5)))
        cases.append((f'ts_dist_high_pct(close, {w})', rolling(c, w, lambda a: a[-1]/a.max()-1)))
        cases.append((f'ts_dist_low_pct(close, {w})', rolling(c, w, lambda a: a[-1]/a.min()-1)))
        tsh = np.full(T, np.nan); tsl = np.full(T, np.nan)
        for i in range(w - 1, T):
            win = c[i-w+1:i+1]
            if np.isnan(win).any(): continue
            tsh[i] = w - 1 - int(np.argmax(win))
            tsl[i] = w - 1 - int(np.argmin(win))
        cases.append((f'ts_time_since_high(close, {w})', tsh))
        cases.append((f'ts_time_since_low(close, {w})', tsl))
        sl, r2, tr = ols_slope_r2(c, w)
        cases.append((f'ts_slope(close, {w})', sl))
        cases.append((f'ts_r2(close, {w})', r2))
        cases.append((f'ts_trend(close, {w})', tr))
        cases.append((f'ts_cycle(close, {w})', c - tr))
        resid = np.full(T, np.nan); slpct = np.full(T, np.nan)
        for i in range(w - 1, T):
            win = c[i-w+1:i+1]
            if np.isnan(win).any(): continue
            resid[i] = win[-1] - tr[i]
            slpct[i] = sl[i] * (w - 1) / win.mean()
        cases.append((f'ts_residual(close, {w})', resid))
        cases.append((f'ts_slope_pct(close, {w})', slpct))
        cases.append((f'ema(close, {w})', ema_strict(c, w)))
        cases.append((f'ewma(close, 0.2)', ema_seed(c, 0.2)))
        cases.append((f'ema_halflife(close, {w/2})', ema_seed(c, 1 - 2 ** (-1 / (w/2)))))
        denom = w * (w + 1) / 2
        cases.append((f'wma(close, {w})', rolling(c, w, lambda a: np.sum(np.arange(1, w+1) * a) / denom)))
        cases.append((f'ts_highpass(close, {w})', c - rolling(c, w, lambda a: a.mean())))
        cases.append((f'ts_lowpass(close, {w})', rolling(c, w, lambda a: a.mean())))
        def streak_ref(series, w):
            out = np.full(len(series), np.nan)
            for i in range(1, len(series)):
                if np.isnan(series[i]) or np.isnan(series[i-1]): continue
                d = np.sign(series[i] - series[i-1])
                if d == 0:
                    out[i] = 0; continue
                cnt = 1
                for k in range(2, min(w, i) + 1):
                    if np.isnan(series[i-k]) or np.isnan(series[i-k+1]): break
                    dd = np.sign(series[i-k+1] - series[i-k])
                    if dd == d: cnt += 1
                    else: break
                out[i] = d * cnt
            return out
        cases.append((f'ts_streak(close, {w})', streak_ref(c, w)))
        cases.append((f'ts_run_length(close, {w})', streak_ref(c, w)))
        def dircons(series, w):
            out = np.full(len(series), np.nan)
            for i in range(w, len(series)):
                if np.isnan(series[i-w:i+1]).any(): continue
                diffs = np.sign(np.diff(series[i-w:i+1]))
                nz = diffs[diffs != 0]
                if len(nz) < 2:
                    out[i] = np.nan; continue
                same = np.sum(nz[1:] == nz[:-1]); out[i] = same / (len(nz) - 1)
            return out
        cases.append((f'ts_direction_consistency(close, {w})', dircons(c, w)))
        def upratio(series, w):
            out = np.full(len(series), np.nan)
            for i in range(w, len(series)):
                if np.isnan(series[i-w:i+1]).any(): continue
                diffs = np.diff(series[i-w:i+1])
                nz = diffs[diffs != 0]
                out[i] = np.sum(nz > 0) / len(nz) if len(nz) > 0 else 0.5
            return out
        cases.append((f'ts_up_ratio(close, {w})', upratio(c, w)))
        cases.append((f'ts_down_ratio(close, {w})', 1 - upratio(c, w)))
        cases.append((f'ts_win_rate(x, {w})', rolling(x, w, lambda a: np.mean(a > 0))))
    # correlations / betas
    for w in [20, 50]:
        cases.append((f'rolling_corr(x, y, {w})', rolling2(x, y, w, lambda a, b: np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan)))
        cases.append((f'rolling_cov(x, y, {w})', rolling2(x, y, w, lambda a, b: np.cov(a, b, ddof=1)[0, 1])))
        def beta_ref(a, b):
            xm, ym = b.mean(), a.mean()
            sxx = np.sum((b - xm) ** 2)
            if sxx == 0: return np.nan
            return np.sum((b - xm) * (a - ym)) / sxx
        def alpha_ref(a, b):
            xm, ym = b.mean(), a.mean()
            sxx = np.sum((b - xm) ** 2)
            if sxx == 0: return np.nan
            bb = np.sum((b - xm) * (a - ym)) / sxx
            return ym - bb * xm
        cases.append((f'rolling_beta(y, x, {w})', rolling2(y, x, w, beta_ref)))
        cases.append((f'rolling_alpha(y, x, {w})', rolling2(y, x, w, alpha_ref)))
        def resid_ref(a, b):
            bb = beta_ref(a, b); aa = alpha_ref(a, b)
            return a[-1] - (aa + bb * b[-1]) if np.isfinite(bb) else np.nan
        cases.append((f'rolling_resid(y, x, {w})', rolling2(y, x, w, resid_ref)))
        cases.append((f'orthogonality_resid(y, x, {w})', rolling2(y, x, w, resid_ref)))
        def rankcorr_ref(a, b):
            ra = pd.Series(a).rank().values; rb = pd.Series(b).rank().values
            if ra.std() == 0 or rb.std() == 0: return np.nan
            return np.corrcoef(ra, rb)[0, 1]
        cases.append((f'rolling_rank_corr(x, y, {w})', rolling2(x, y, w, rankcorr_ref)))
        # corr change
        cr = np.full(T, np.nan)
        for i in range(2 * w - 1, T):
            c1 = np.corrcoef(x[i-w+1:i+1], y[i-w+1:i+1])[0, 1]
            c0 = np.corrcoef(x[i-2*w+1:i-w+1], y[i-2*w+1:i-w+1])[0, 1]
            cr[i] = c1 - c0
        cases.append((f'corr_change(x, y, {w})', cr))
        # conditional corr
        cc = np.full(T, np.nan)
        for i in range(w - 1, T):
            win_c = D['cond'][i-w+1:i+1]
            sel = win_c > 0
            if sel.sum() >= 2 and x[i-w+1:i+1][sel].std() > 0 and y[i-w+1:i+1][sel].std() > 0:
                cc[i] = np.corrcoef(x[i-w+1:i+1][sel], y[i-w+1:i+1][sel])[0, 1]
        cases.append((f'conditional_corr(x, y, cond, {w})', cc))
    # autocorr
    for lag in [1, 5]:
        ac = np.full(T, np.nan)
        w = 30
        for i in range(w - 1, T):
            a = c[i-w+1+lag:i+1]; b = c[i-w+1:i+1-lag]
            if len(a) >= 2 and a.std() > 0 and b.std() > 0:
                ac[i] = np.corrcoef(a, b)[0, 1]
        cases.append((f'ts_autocorr(close, 30, {lag})', ac))
    # lead lag
    for w, ml in [(30, 5)]:
        lag_out = np.full(T, np.nan); corr_out = np.full(T, np.nan)
        for i in range(w - 1 + ml, T - ml):
            bestk = None; bestabs = -1; bestr = None
            for k in sorted(range(-ml, ml + 1), key=lambda value: (abs(value), value)):
                av = []; bv = []; ok = True
                for t in range(i - w + 1, i + 1):
                    tt = t - k
                    if tt < 0 or tt >= T: ok = False; break
                    av.append(x[t]); bv.append(y[tt])
                if not ok: continue
                av = np.array(av); bv = np.array(bv)
                if av.std() == 0 or bv.std() == 0: continue
                r = np.corrcoef(av, bv)[0, 1]
                if abs(r) > bestabs:
                    bestabs = abs(r); bestk = k; bestr = r
            if bestk is not None:
                lag_out[i] = bestk; corr_out[i] = bestr
        cases.append((f'lead_lag_best_lag(x, y, {w}, {ml})', lag_out))
        cases.append((f'lead_lag_best_corr(x, y, {w}, {ml})', corr_out))
    # calendar ops
    dates = D['dates']
    cl = cal_lag_ref(c, dates, 1)
    cases.append(('cal_lag(close, 1)', cl))
    cases.append(('cal_diff(close, 1)', c - cl))
    cases.append(('cal_pct_change(close, 1)', c / cl - 1))
    cases.append(('cal_yoy(close, 12)', c / cal_lag_ref(c, dates, 12) - 1))
    # decomposition / recursive
    for w, lam in [(20, 100.0), (30, 500.0)]:
        hpt = hp_trend(c, w, lam)
        cases.append((f'ts_hp_trend(close, {w}, {lam})', hpt))
        cases.append((f'ts_hp_cycle(close, {w}, {lam})', c - hpt))
    def kalman(x, q, r):
        out = np.full(len(x), np.nan)
        state = None; P = 0.0; poisoned = False
        for i, v in enumerate(x):
            if np.isnan(v):
                if state is not None: poisoned = True
                continue
            if poisoned: continue
            if state is None:
                state = v; P = 0.0; out[i] = state; continue
            Ppred = P + q; K = Ppred / (Ppred + r)
            state = state + K * (v - state); P = (1 - K) * Ppred
            out[i] = state
        return out
    cases.append(('ts_kalman(close, 0.1, 0.5)', kalman(c, 0.1, 0.5)))
    def holt(x, alpha, beta):
        out = np.full(len(x), np.nan)
        finite = [i for i, v in enumerate(x) if not np.isnan(v)]
        if not finite: return out
        i0 = finite[0]; L = x[i0]; Tr = 0.0; out[i0] = L
        if len(finite) >= 2:
            i1 = finite[1]; dt = i1 - i0
            Tr = (x[i1] - L) / dt
            Lprev = L
            L = alpha * x[i1] + (1 - alpha) * (Lprev + Tr * dt)
            Tr = beta * (L - Lprev) / dt + (1 - beta) * Tr
            out[i1] = L
            for idx in range(2, len(finite)):
                i = finite[idx]; ip = finite[idx - 1]; dt = i - ip
                Lprev = L
                L = alpha * x[i] + (1 - alpha) * (Lprev + Tr * dt)
                Tr = beta * (L - Lprev) / dt + (1 - beta) * Tr
                out[i] = L
        return out
    cases.append(('ts_holt(close, 0.3, 0.1)', holt(c, 0.3, 0.1)))
    per = 10
    sa = np.full(T, np.nan)
    for i in range(per, T):
        vals = [c[j] for j in range(i - per, -1, -per) if not np.isnan(c[j])]
        if vals:
            s = np.mean(vals)
            if s != 0: sa[i] = c[i] / s - 1
    cases.append((f'ts_seasonal_adjust(close, {per})', sa))
    # stats distribution
    for w in [20, 50]:
        cases.append((f'ts_skew(close, {w})', rolling(c, w, lambda a: stats.skew(a, bias=False) if a.std() > 0 else np.nan)))
        cases.append((f'ts_kurt(close, {w})', rolling(c, w, lambda a: stats.kurtosis(a, bias=False) if a.std() > 0 else np.nan)))
        def cvar(a, alpha):
            k = max(1, int(np.floor(alpha * len(a))))
            return np.sort(a)[:k].mean()
        cases.append((f'ts_cvar(x, {w}, 0.1)', rolling(x, w, lambda a: cvar(a, 0.1))))
        cases.append((f'ts_hist_var(x, {w}, 0.1)', rolling(x, w, lambda a: np.quantile(a, 0.1, method='linear'))))
        cases.append((f'ts_tail_contrib(x, {w}, 0.2)', rolling(x, w, lambda a: np.sort(np.abs(a))[::-1][:max(1, int(np.floor(0.2*w)))].sum() / np.abs(a).sum() if np.abs(a).sum() > 0 else np.nan)))
        def jumpfrac(a, z):
            sd = a.std(ddof=1)
            if sd == 0: return np.mean(a != a.mean())
            return np.mean(np.abs(a - a.mean()) > z * sd)
        cases.append((f'ts_jump_fraction(x, {w}, 2)', rolling(x, w, lambda a: jumpfrac(a, 2))))
        cases.append((f'ts_upside_std(x, {w})', rolling(x, w, lambda a: np.sqrt(np.mean(np.maximum(a, 0) ** 2)))))
        cases.append((f'ts_downside_std(x, {w})', rolling(x, w, lambda a: np.sqrt(np.mean(np.minimum(a, 0) ** 2)))))
        cases.append((f'ts_cv(close, {w})', rolling(c, w, lambda a: a.std(ddof=1) / abs(a.mean()) if a.std(ddof=1) >= 0 and a.mean() != 0 else np.nan)))
        def volvol(series, w1, w2):
            vol = pd.Series(series).rolling(w1).std(ddof=1).values
            return pd.Series(vol).rolling(w2).std(ddof=1).values
        cases.append((f'ts_vol_of_vol(close, 10, 20)', volvol(c, 10, 20)))
        # conditional means
        def mean_if(series, cond, w, mode='mean'):
            out = np.full(len(series), np.nan)
            for i in range(w - 1, len(series)):
                xs = series[i-w+1:i+1]; cs = cond[i-w+1:i+1]
                if np.isnan(xs).any() or np.isnan(cs).any(): continue
                sel = xs[cs != 0]
                if mode == 'mean':
                    if len(sel) > 0: out[i] = sel.mean()
                else:
                    out[i] = sel.sum()
            return out
        cases.append((f'ts_mean_if(x, cond, {w})', mean_if(x, D['cond'], w, 'mean')))
        cases.append((f'ts_sum_if(x, cond, {w})', mean_if(x, D['cond'], w, 'sum')))
        cnt = np.full(T, np.nan)
        for i in range(w - 1, T):
            cs = D['cond'][i-w+1:i+1]
            if not np.isnan(cs).any(): cnt[i] = np.sum(cs != 0)
        cases.append((f'ts_count_if(cond, {w})', cnt))
        # ts_bin
        tb = np.full(T, np.nan)
        for i in range(w - 1, T):
            win = c[i-w+1:i+1]
            if np.isnan(win).any(): continue
            b = 0
            for j in range(1, 4):
                th = np.quantile(win, j / 4, method='linear')
                if c[i] > th: b = j
            tb[i] = b
        cases.append((f'ts_bin(close, {w}, 4)', tb))
    # scale ops
    for w in [20, 30]:
        m = rolling(c, w, lambda a: a.mean())
        cases.append((f'ts_minmax(close, {w})', rolling(c, w, lambda a: (a[-1]-a.min())/(a.max()-a.min()) if a.max()>a.min() else 0.5)))
        cases.append((f'ts_demean(close, {w})', c - m))
        def wins(a, loq, hiq):
            lo = np.quantile(a, loq, method='linear'); hi = np.quantile(a, hiq, method='linear')
            return min(hi, max(lo, a[-1]))
        cases.append((f'winsorize_ts(close, 0.1, 0.9, {w})', rolling(c, w, lambda a: wins(a, 0.1, 0.9))))
        def wmad(a, k):
            med = np.median(a); mad = np.median(np.abs(a - med))
            lo = med - k*1.4826*mad; hi = med + k*1.4826*mad
            return min(hi, max(lo, a[-1]))
        cases.append((f'winsorize_mad_ts(close, 3, {w})', rolling(c, w, lambda a: wmad(a, 3))))
        ns = np.full(T, np.nan)
        for i in range(w - 1, T):
            win = c[i-w+1:i+1]
            if np.isnan(win).any(): continue
            ns[i] = stats.norm.ppf(rank_local(c[i], win))
        cases.append((f'ts_normal_score(close, {w})', ns))
    # combination
    cases.append(('weighted_sum(x, 0.3, y, 0.7)', 0.3*x + 0.7*y))
    cases.append(('mean_multi(x, y, z)', (x + y + z) / 3))
    cases.append(('sum_multi(x, y, z)', x + y + z))
    def meanz(w, a, b):
        out = np.full(len(a), np.nan)
        for i in range(w - 1, len(a)):
            sa = a[i-w+1:i+1]; sb = b[i-w+1:i+1]
            if np.isnan(sa).any() or np.isnan(sb).any(): continue
            da = sa.std(ddof=1); db = sb.std(ddof=1)
            if da <= 0 or db <= 0: continue
            out[i] = ((a[i]-sa.mean())/da + (b[i]-sb.mean())/db) / 2
        return out
    cases.append(('mean_z(20, x, y)', meanz(20, x, y)))
    cases.append(('pca_score(20, x, y)', pca_ref(20, x, y)))
    cases.append(('pca_score(20, x, y, z)', pca_ref(20, x, y, z)))
    return D, cases

def rolling2(a, b, w, fn):
    a = np.asarray(a, float); b = np.asarray(b, float)
    out = np.full(len(a), np.nan)
    for i in range(w - 1, len(a)):
        wa = a[i-w+1:i+1]; wb = b[i-w+1:i+1]
        if np.isnan(wa).any() or np.isnan(wb).any(): continue
        try: out[i] = fn(wa, wb)
        except Exception: out[i] = np.nan
    return out

def pca_ref(w, *cols):
    cols = [np.asarray(c, float) for c in cols]
    T = len(cols[0]); k = len(cols)
    out = np.full(T, np.nan)
    for i in range(w - 1, T):
        xs = [c[i-w+1:i+1] for c in cols]
        if any(np.isnan(x).any() for x in xs): continue
        zs = []; ok = True
        for x in xs:
            sd = x.std(ddof=1)
            if sd <= 0: ok = False; break
            zs.append((x - x.mean()) / sd)
        if not ok: continue
        Z = np.vstack(zs)
        C = np.cov(Z, ddof=1)
        vals, vecs = np.linalg.eigh(C)
        v = vecs[:, np.argmax(vals)]
        if v.sum() < 0 or (v.sum() == 0 and v[0] < 0): v = -v
        out[i] = np.dot(v, [z[-1] for z in zs])
    return out

if __name__ == '__main__':
    D, cases = build_cases()
    payload = to_payload(D, [f for f, _ in cases])
    results = run_node(payload)
    failed = 0
    maxerr = 0.0
    for (formula, ref), res in zip(cases, results):
        if not res.get('ok'):
            print('FAIL(parse/eval):', formula, res.get('error')); failed += 1; continue
        got = arr(res['values']); ref = np.asarray(ref, float)
        if got.shape != ref.shape:
            print('FAIL(shape):', formula, got.shape, ref.shape); failed += 1; continue
        nan_ref = np.isnan(ref); nan_got = np.isnan(got)
        if not np.array_equal(nan_ref, nan_got):
            # allow tiny edge differences? report
            diffn = np.where(nan_ref != nan_got)[0]
            print('FAIL(nan):', formula, 'positions', diffn[:10], 'got', got[diffn[:5]], 'ref', ref[diffn[:5]])
            failed += 1; continue
        mask = ~nan_ref
        if mask.any():
            err = np.max(np.abs(got[mask] - ref[mask]) / np.maximum(1.0, np.abs(ref[mask])))
            maxerr = max(maxerr, err)
            if err > 1e-8:
                idx = np.where(mask)[0][np.argmax(np.abs(got[mask] - ref[mask]) / np.maximum(1.0, np.abs(ref[mask])))]
                print('FAIL(value):', formula, 'maxerr', err, 'at', idx, 'got', got[idx], 'ref', ref[idx])
                failed += 1; continue
    print(f'cases={len(cases)} failed={failed} max_rel_err={maxerr:.3e}')
    sys.exit(1 if failed else 0)
