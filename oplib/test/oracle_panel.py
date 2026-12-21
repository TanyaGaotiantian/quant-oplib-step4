#!/usr/bin/env python3
import sys, os, json, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from oracle_core import CLI, OPLIB, run_node

def make_panel(T=30, N=5, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (T, N))
    y = 0.5 * x + rng.normal(0, 0.5, (T, N))
    z = rng.normal(1, 2, (T, N))
    x[3, 1] = np.nan; x[10, 4] = np.nan; y[12, 0] = np.nan
    z[5, 2] = np.nan
    grp = np.tile(np.array([1, 1, 2, 2, 3], float), (T, 1))
    return {'x': x, 'y': y, 'z': z, 'grp': grp}

def clean_list(a):
    if isinstance(a, list): return [clean_list(x) for x in a]
    if isinstance(a, float) and np.isnan(a): return None
    return a
def run_panel(D, formulas):
    cols = {k: clean_list(v.tolist()) for k, v in D.items()}
    payload = {'columns': cols, 'formulas': [{'id': i, 'expr': f} for i, f in enumerate(formulas)],
               'options': {'symbols': list(cols.keys())}}
    return run_node(payload)

def asarr(v): return np.array(v, float)

def cs_ref_row(row, fn):
    out = np.full(len(row), np.nan)
    valid = np.isfinite(row)
    vals = row[valid]
    if len(vals) == 0: return out
    res = fn(row, vals, valid)
    if np.isscalar(res): out[valid] = res
    else: out[:] = res
    return out

def cs_map(M, fn):
    return np.vstack([fn(M[i]) for i in range(M.shape[0])])

def ref(M, op, *params):
    T, N = M.shape
    out = np.full((T, N), np.nan)
    for i in range(T):
        row = M[i].copy(); valid = np.isfinite(row); vals = row[valid]
        if len(vals) == 0: continue
        if op == 'mean': out[i, valid] = vals.mean()
        elif op == 'sum': out[i, valid] = vals.sum()
        elif op == 'median': out[i, valid] = np.median(vals)
        elif op == 'min': out[i, valid] = vals.min()
        elif op == 'max': out[i, valid] = vals.max()
        elif op == 'range': out[i, valid] = vals.max() - vals.min()
        elif op == 'quantile': out[i, valid] = np.quantile(vals, params[0], method='linear')
        elif op == 'std':
            ddof = params[0] if params else 1
            if len(vals) > ddof: out[i, valid] = vals.std(ddof=ddof)
        elif op == 'rank':
            s = pd.Series(row); r = s.rank(method='average').values; out[i] = r
        elif op == 'pct':
            n = len(vals)
            if n == 1: out[i, valid] = 0.5
            else:
                s = pd.Series(row); r = s.rank(method='average').values
                out[i, valid] = (r[valid] - 1) / (n - 1)
        elif op == 'demean': out[i, valid] = vals - vals.mean()
        elif op == 'zscore':
            if len(vals) >= 2:
                sd = vals.std(ddof=1)
                if sd > 0: out[i, valid] = (vals - vals.mean()) / sd
        elif op == 'dispersion':
            if len(vals) >= 2:
                sd = vals.std(ddof=1); m = vals.mean()
                if m != 0: out[i, valid] = sd / abs(m)
        elif op == 'iqr': out[i, valid] = np.quantile(vals, 0.75, method='linear') - np.quantile(vals, 0.25, method='linear')
        elif op == 'hls':
            p = params[0]; out[i, valid] = np.quantile(vals, 1 - p, method='linear') - np.quantile(vals, p, method='linear')
        elif op == 'conc':
            a = np.abs(vals); s = a.sum()
            if s > 0: out[i, valid] = np.sum((a / s) ** 2)
        elif op == 'breadth': out[i, valid] = np.mean(vals > 0)
        elif op == 'topcontrib':
            p = params[0]; a = np.sort(np.abs(vals))[::-1]; s = a.sum()
            if s > 0:
                k = max(1, int(np.floor(len(vals) * p)))
                out[i, valid] = a[:k].sum() / s
        elif op == 'winsor':
            loq, hiq = params; lo = np.quantile(vals, loq, method='linear'); hi = np.quantile(vals, hiq, method='linear')
            out[i, valid] = np.clip(vals, lo, hi)
        elif op == 'winsor_mad':
            k = params[0]; med = np.median(vals); mad = np.median(np.abs(vals - med))
            lo = med - k * 1.4826 * mad; hi = med + k * 1.4826 * mad
            out[i, valid] = np.clip(vals, lo, hi)
    return out

def group_ref(M, G, mode):
    out = np.full(M.shape, np.nan)
    for i in range(M.shape[0]):
        for g in np.unique(G[i][np.isfinite(G[i])]):
            idx = np.where((G[i] == g) & np.isfinite(M[i]))[0]
            if len(idx) == 0: continue
            vals = M[i, idx]
            if mode == 'demean':
                out[i, idx] = vals - vals.mean()
            elif len(vals) >= 2:
                sd = vals.std(ddof=1)
                if sd > 0: out[i, idx] = (vals - vals.mean()) / sd
    return out

def rankcorr_ref(A, B):
    T, N = A.shape; out = np.full((T, N), np.nan)
    for i in range(T):
        valid = np.isfinite(A[i]) & np.isfinite(B[i])
        if valid.sum() < 3: continue
        ra = pd.Series(A[i][valid]).rank().values; rb = pd.Series(B[i][valid]).rank().values
        if ra.std() == 0 or rb.std() == 0: continue
        r = np.corrcoef(ra, rb)[0, 1]
        out[i, valid] = r
    return out

def resid_ref(Y, X):
    T, N = Y.shape; out = np.full((T, N), np.nan)
    for i in range(T):
        valid = np.isfinite(Y[i]) & np.isfinite(X[i])
        if valid.sum() < 3: continue
        yv = Y[i, valid]; xv = X[i, valid]
        if xv.std() == 0: continue
        b, a = np.polyfit(xv, yv, 1)
        out[i, valid] = yv - (a + b * xv)
    return out

def resid2_ref(Y, X1, X2):
    T, N = Y.shape; out = np.full((T, N), np.nan)
    for i in range(T):
        valid = np.isfinite(Y[i]) & np.isfinite(X1[i]) & np.isfinite(X2[i])
        if valid.sum() < 4: continue
        yv = Y[i, valid]; A = np.column_stack([np.ones(valid.sum()), X1[i, valid], X2[i, valid]])
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        out[i, valid] = yv - A @ coef
    return out

if __name__ == '__main__':
    D = make_panel()
    x, y, z, grp = D['x'], D['y'], D['z'], D['grp']
    cases = []
    def add(f, refv): cases.append((f, refv))
    add('cs_mean(x)', ref(x, 'mean')); add('cs_sum(x)', ref(x, 'sum')); add('cs_median(x)', ref(x, 'median'))
    add('cs_min(x)', ref(x, 'min')); add('cs_max(x)', ref(x, 'max')); add('cs_range(x)', ref(x, 'range'))
    add('cs_quantile(x, 0.3)', ref(x, 'quantile', 0.3)); add('cs_std(x)', ref(x, 'std', 1)); add('cs_std(x, 0)', ref(x, 'std', 0))
    add('cs_rank(x)', ref(x, 'rank')); add('cs_pct(x)', ref(x, 'pct')); add('cs_demean(x)', ref(x, 'demean'))
    add('cs_zscore(x)', ref(x, 'zscore')); add('cs_dispersion(x)', ref(x, 'dispersion')); add('cs_iqr(x)', ref(x, 'iqr'))
    add('cs_high_low_spread(x, 0.2)', ref(x, 'hls', 0.2)); add('cs_concentration(x)', ref(x, 'conc'))
    add('cs_breadth(x)', ref(x, 'breadth')); add('cs_top_contribution(x, 0.4)', ref(x, 'topcontrib', 0.4))
    add('cs_tail_contribution(x, 0.4)', ref(x, 'topcontrib', 0.4))
    add('winsorize_cs(x, 0.1, 0.9)', ref(x, 'winsor', 0.1, 0.9)); add('winsorize_mad_cs(x, 2)', ref(x, 'winsor_mad', 2))
    add('cs_group_demean(x, grp)', group_ref(x, grp, 'demean')); add('cs_group_zscore(x, grp)', group_ref(x, grp, 'zscore'))
    add('cs_industry_neutral(x, grp)', group_ref(x, grp, 'demean'))
    add('cs_rank_corr(x, y)', rankcorr_ref(x, y)); add('cs_resid(y, x)', resid_ref(y, x)); add('cs_resid2(z, x, y)', resid2_ref(z, x, y))
    # panel time-series checks
    def ts_sma(M, w):
        out = np.full(M.shape, np.nan)
        for j in range(M.shape[1]):
            for i in range(w - 1, M.shape[0]):
                win = M[i-w+1:i+1, j]
                if not np.isnan(win).any(): out[i, j] = win.mean()
        return out
    def ts_corr(A, B, w):
        out = np.full(A.shape, np.nan)
        for j in range(A.shape[1]):
            for i in range(w - 1, A.shape[0]):
                wa = A[i-w+1:i+1, j]; wb = B[i-w+1:i+1, j]
                if np.isnan(wa).any() or np.isnan(wb).any(): continue
                if wa.std() > 0 and wb.std() > 0: out[i, j] = np.corrcoef(wa, wb)[0, 1]
        return out
    add('sma(x, 5)', ts_sma(x, 5)); add('rolling_corr(x, y, 10)', ts_corr(x, y, 10))
    add('cs_demean(sma(x, 5))', ref(ts_sma(x, 5), 'demean'))
    add('sma(cs_demean(x), 5)', ts_sma(ref(x, 'demean'), 5))
    scalar_ops = ['cs_mean','cs_sum','cs_median','cs_min','cs_max','cs_range','cs_quantile','cs_std','cs_dispersion','cs_iqr','cs_high_low_spread','cs_concentration','cs_breadth','cs_top_contribution','cs_tail_contribution']
    newcases = []
    for f, rv in cases:
        rv = np.asarray(rv, float)
        base = f.split('(')[0]
        if base in scalar_ops and rv.ndim == 2:
            # each row value is identical across valid cells; for empty rows NaN
            vec = np.array([row[np.isfinite(row)][0] if np.isfinite(row).any() else np.nan for row in rv])
            rv = vec
        newcases.append((f, rv))
    cases = newcases
    results = run_panel(D, [f for f, _ in cases])
    failed = 0; maxerr = 0.0
    for (f, rv), res in zip(cases, results):
        if not res.get('ok'):
            print('FAIL(eval)', f, res.get('error')); failed += 1; continue
        got = asarr(res['values']); refa = np.asarray(rv, float)
        if got.shape != refa.shape:
            print('FAIL(shape)', f, got.shape, refa.shape); failed += 1; continue
        if not np.array_equal(np.isnan(got), np.isnan(refa)):
            d = np.argwhere(np.isnan(got) != np.isnan(refa)); print('FAIL(nan)', f, d[:5], got[tuple(d[0])], refa[tuple(d[0])]); failed += 1; continue
        m = ~np.isnan(refa)
        if m.any():
            err = np.max(np.abs(got[m] - refa[m]) / np.maximum(1, np.abs(refa[m]))); maxerr = max(maxerr, err)
            if err > 1e-9:
                print('FAIL(val)', f, err); failed += 1
    print(f'panel cases={len(cases)} failed={failed} max_rel_err={maxerr:.3e}')
    sys.exit(1 if failed else 0)
