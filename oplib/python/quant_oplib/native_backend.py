#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native Numba backend for the quant-oplib traversal operator subset.

Semantics are ported 1:1 from the Node/mathjs operator implementations in oplib/src/ops.
This module is an acceleration backend; `native_parity.py` checks each traversal option
formula against the Node library on real/random data before use.
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit

# ----------------------------------------------------------------------------- helpers
@njit(cache=True)
def _fin(x):
    return np.isfinite(x)

@njit(cache=True)
def _neumaier_nonan(x, s, e):
    sm = 0.0; c = 0.0
    for i in range(s, e + 1):
        v = x[i]
        tt = sm + v
        if abs(sm) >= abs(v):
            c += (sm - tt) + v
        else:
            c += (v - tt) + sm
        sm = tt
    return sm + c

@njit(cache=True)
def _mean(x, s, e):
    n = e - s + 1
    if n <= 0:
        return np.nan
    for i in range(s, e + 1):
        if not np.isfinite(x[i]):
            return np.nan
    return _neumaier_nonan(x, s, e) / n

@njit(cache=True)
def _mean_nonan(x, s, e):
    n = e - s + 1
    return _neumaier_nonan(x, s, e) / n

@njit(cache=True)
def _var(x, s, e, ddof):
    n = e - s + 1
    if n - ddof <= 0:
        return np.nan
    for i in range(s, e + 1):
        if not np.isfinite(x[i]):
            return np.nan
    m = _neumaier_nonan(x, s, e) / n
    ss = 0.0; c = 0.0
    for i in range(s, e + 1):
        d = x[i] - m
        sq = d * d
        tt = ss + sq
        if abs(ss) >= abs(sq):
            c += (ss - tt) + sq
        else:
            c += (sq - tt) + ss
        ss = tt
    v = (ss + c) / (n - ddof)
    if v < 0.0 and v > -1e-15:
        return 0.0
    return v

@njit(cache=True)
def _all_finite(x, s, e):
    for i in range(s, e + 1):
        if not np.isfinite(x[i]):
            return False
    return True

@njit(cache=True)
def _safe_div_scalar(a, b):
    if (not np.isfinite(a)) or (not np.isfinite(b)) or b == 0.0:
        return np.nan
    return a / b

@njit(cache=True)
def _norm_ppf(p):
    if np.isnan(p) or p < 0.0 or p > 1.0:
        return np.nan
    if p == 0.0:
        return -np.inf
    if p == 1.0:
        return np.inf
    a0=-3.969683028665376e+01; a1=2.209460984245205e+02; a2=-2.759285104469687e+02
    a3=1.383577518672690e+02; a4=-3.066479806614716e+01; a5=2.506628277459239e+00
    b0=-5.447609879822406e+01; b1=1.615858368580409e+02; b2=-1.556989798598866e+02
    b3=6.680131188771972e+01; b4=-1.328068155288572e+01
    c0=-7.784894002430293e-03; c1=-3.223964580411365e-01; c2=-2.400758277161838e+00
    c3=-2.549732539343734e+00; c4=4.374664141464968e+00; c5=2.938163982698783e+00
    d0=7.784695709041462e-03; d1=3.224671290700398e-01; d2=2.445134137142996e+00; d3=3.754408661907416e+00
    plow=0.02425; phigh=1.0-plow
    if p < plow:
        q = np.sqrt(-2.0*np.log(p))
        x = (((((c0*q+c1)*q+c2)*q+c3)*q+c4)*q+c5)/((((d0*q+d1)*q+d2)*q+d3)*q+1.0)
    elif p <= phigh:
        q = p - 0.5; r = q*q
        x = (((((a0*r+a1)*r+a2)*r+a3)*r+a4)*r+a5)*q/(((((b0*r+b1)*r+b2)*r+b3)*r+b4)*r+1.0)
    else:
        q = np.sqrt(-2.0*np.log(1.0-p))
        x = -(((((c0*q+c1)*q+c2)*q+c3)*q+c4)*q+c5)/((((d0*q+d1)*q+d2)*q+d3)*q+1.0)
    ## Halley refinement using math.erfc
    for _ in range(2):
        e = 0.5*math.erfc(-x/np.sqrt(2.0)) - p
        u = e*np.sqrt(2.0*np.pi)*np.exp(0.5*x*x)
        x = x - u/(1.0 + 0.5*x*u)
    return x

@njit(cache=True)
def _median_sorted(sorted_arr, n):
    if n <= 0:
        return np.nan
    mid = n // 2
    if n % 2 == 1:
        return sorted_arr[mid]
    return 0.5*(sorted_arr[mid-1] + sorted_arr[mid])

@njit(cache=True)
def _quantile_sorted(sorted_arr, n, q):
    if n <= 0 or (not np.isfinite(q)) or q < 0.0 or q > 1.0:
        return np.nan
    if n == 1:
        return sorted_arr[0]
    pos = (n-1)*q
    lo = int(np.floor(pos)); hi = int(np.ceil(pos))
    if lo == hi:
        return sorted_arr[lo]
    return sorted_arr[lo] + (pos-lo)*(sorted_arr[hi]-sorted_arr[lo])

@njit(cache=True)
def _window_ok(x, s, e):
    for i in range(s, e+1):
        if not np.isfinite(x[i]):
            return False
    return True

@njit(cache=True)
def _sorted_window(x, s, e, buf):
    w = e - s + 1
    for j in range(w):
        buf[j] = x[s+j]
    # insertion sort? use np.sort on view
    b = np.sort(buf[:w])
    return b

@njit(cache=True)
def _median_mad(x, s, e):
    w = e - s + 1
    if not _window_ok(x, s, e):
        return np.nan, np.nan
    a = np.empty(w)
    for j in range(w):
        a[j] = x[s+j]
    a = np.sort(a)
    med = _median_sorted(a, w)
    dev = np.empty(w)
    for j in range(w):
        dev[j] = abs(a[j] - med)
    dev = np.sort(dev)
    mad = _median_sorted(dev, w)
    return med, mad

# ----------------------------------------------------------------------------- basic vector transforms
@njit(cache=True)
def delay_vec(x, lag):
    T = x.shape[0]
    out = np.full(T, np.nan)
    if lag == 0:
        return x.copy()
    for i in range(lag, T):
        v = x[i-lag]
        out[i] = v if np.isfinite(v) else np.nan
    return out

@njit(cache=True)
def diff_vec(x, lag):
    T = x.shape[0]
    out = np.full(T, np.nan)
    for i in range(lag, T):
        a = x[i]; b = x[i-lag]
        if np.isfinite(a) and np.isfinite(b):
            out[i] = a - b
    return out

@njit(cache=True)
def pct_change_vec(x, lag):
    T = x.shape[0]
    out = np.full(T, np.nan)
    for i in range(lag, T):
        a = x[i]; b = x[i-lag]
        if np.isfinite(a) and np.isfinite(b) and b != 0.0:
            out[i] = a/b - 1.0
    return out

@njit(cache=True)
def cal_lag_vec(x, idx):
    T = x.shape[0]
    out = np.full(T, np.nan)
    for i in range(T):
        j = idx[i]
        if j >= 0:
            v = x[j]
            if np.isfinite(v):
                out[i] = v
    return out

@njit(cache=True)
def cal_diff_vec(x, idx):
    l = cal_lag_vec(x, idx)
    T = x.shape[0]
    out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(x[i]) and np.isfinite(l[i]):
            out[i] = x[i] - l[i]
    return out

@njit(cache=True)
def cal_pct_change_vec(x, idx):
    l = cal_lag_vec(x, idx)
    T = x.shape[0]
    out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(x[i]) and np.isfinite(l[i]) and l[i] != 0.0:
            out[i] = x[i]/l[i] - 1.0
    return out

@njit(cache=True)
def roll_mean_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        out[i] = _mean(x, i-w+1, i)
    return out

@njit(cache=True)
def sma_vec(x, w):
    return roll_mean_vec(x, w)

@njit(cache=True)
def ema_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    if w <= 0 or T < w:
        return out
    alpha = 2.0/(w+1.0)
    seed_ok = True; s = 0.0
    for i in range(w):
        if not np.isfinite(x[i]):
            seed_ok = False
            break
        s += x[i]
    if not seed_ok:
        return out
    prev = s / w
    out[w-1] = prev
    for i in range(w, T):
        v = x[i]
        if not np.isfinite(v):
            break
        prev = alpha*v + (1.0-alpha)*prev
        out[i] = prev
    return out

@njit(cache=True)
def ema_seed_vec(x, alpha):
    T = x.shape[0]; out = np.full(T, np.nan)
    have = False; prev = 0.0
    for i in range(T):
        v = x[i]
        if not np.isfinite(v):
            if have:
                break
            continue
        if not have:
            have = True; prev = v; out[i] = prev
        else:
            prev = alpha*v + (1.0-alpha)*prev
            out[i] = prev
    return out

@njit(cache=True)
def wma_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    denom = w*(w+1)/2.0
    for i in range(w-1, T):
        s = 0.0; ok = True
        for k in range(w):
            v = x[i-w+1+k]
            if not np.isfinite(v):
                ok = False; break
            s += (k+1)*v
        if ok:
            out[i] = s/denom
    return out

@njit(cache=True)
def hplain_mean_w(x, fast, slow):
    a = roll_mean_vec(x, fast); b = roll_mean_vec(x, slow)
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(a[i]) and np.isfinite(b[i]):
            out[i] = a[i]-b[i]
    return out

@njit(cache=True)
def slope_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    xm = (w-1)/2.0
    sxx = 0.0
    for k in range(w):
        d = k - xm
        sxx += d*d
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i):
            continue
        ym = 0.0
        for k in range(w):
            ym += x[s+k]
        ym /= w
        sxy = 0.0; syy = 0.0
        for k in range(w):
            dx = k - xm; dy = x[s+k]-ym
            sxy += dx*dy; syy += dy*dy
        if sxx > 0.0:
            slope = sxy/sxx
            intercept = ym - slope*xm
            sse = 0.0
            for k in range(w):
                e = x[s+k] - (intercept + slope*k)
                sse += e*e
            r2 = (1.0 - sse/syy) if syy > 0.0 else 0.0
            if r2 < 0.0 and r2 > -1e-12: r2 = 0.0
            if r2 > 1.0 and r2 < 1.0+1e-12: r2 = 1.0
        else:
            slope = 0.0; intercept = ym; r2 = 0.0
        out[i] = slope
    return out

@njit(cache=True)
def r2_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    xm = (w-1)/2.0
    sxx = 0.0
    for k in range(w):
        d = k - xm; sxx += d*d
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i):
            continue
        ym = 0.0
        for k in range(w):
            ym += x[s+k]
        ym /= w
        sxy = 0.0; syy = 0.0
        for k in range(w):
            dx = k - xm; dy = x[s+k]-ym
            sxy += dx*dy; syy += dy*dy
        if sxx > 0.0:
            slope = sxy/sxx
            intercept = ym - slope*xm
            sse = 0.0
            for k in range(w):
                e = x[s+k] - (intercept + slope*k)
                sse += e*e
            r2 = (1.0 - sse/syy) if syy > 0.0 else 0.0
            if r2 < 0.0 and r2 > -1e-12: r2 = 0.0
            if r2 > 1.0 and r2 < 1.0+1e-12: r2 = 1.0
        else:
            r2 = 0.0
        out[i] = r2
    return out

@njit(cache=True)
def residual_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    xm = (w-1)/2.0
    sxx = 0.0
    for k in range(w):
        d = k - xm; sxx += d*d
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i):
            continue
        ym = 0.0
        for k in range(w):
            ym += x[s+k]
        ym /= w
        sxy = 0.0
        for k in range(w):
            sxy += (k-xm)*(x[s+k]-ym)
        slope = sxy/sxx if sxx > 0.0 else 0.0
        intercept = ym - slope*xm
        out[i] = x[i] - (intercept + slope*(w-1))
    return out

@njit(cache=True)
def trend_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    xm = (w-1)/2.0
    sxx = 0.0
    for k in range(w):
        d = k - xm; sxx += d*d
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i):
            continue
        ym = 0.0
        for k in range(w):
            ym += x[s+k]
        ym /= w
        sxy = 0.0
        for k in range(w):
            sxy += (k-xm)*(x[s+k]-ym)
        slope = sxy/sxx if sxx > 0.0 else 0.0
        intercept = ym - slope*xm
        out[i] = intercept + slope*(w-1)
    return out

@njit(cache=True)
def cycle_vec(x, w):
    tr = trend_vec(x, w)
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(x[i]) and np.isfinite(tr[i]):
            out[i] = x[i] - tr[i]
    return out

@njit(cache=True)
def streak_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(1, T):
        if (not np.isfinite(x[i])) or (not np.isfinite(x[i-1])):
            continue
        d = x[i]-x[i-1]
        sign = 0.0
        if d > 0.0: sign = 1.0
        elif d < 0.0: sign = -1.0
        if sign == 0.0:
            out[i] = 0.0; continue
        cnt = 1
        lim = min(w, i)
        for kk in range(2, lim+1):
            if (not np.isfinite(x[i-kk])) or (not np.isfinite(x[i-kk+1])):
                break
            dd = x[i-kk+1]-x[i-kk]
            if dd > 0.0: s2 = 1.0
            elif dd < 0.0: s2 = -1.0
            else: s2 = 0.0
            if s2 == sign:
                cnt += 1
            else:
                break
        out[i] = sign*cnt
    return out

@njit(cache=True)
def direction_consistency_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w, T):
        ok = True; prev_sign = 0.0; pairs = 0; same = 0
        for k in range(i-w+1, i+1):
            if (not np.isfinite(x[k])) or (not np.isfinite(x[k-1])):
                ok = False; break
            d = x[k]-x[k-1]
            if d > 0.0: s = 1.0
            elif d < 0.0: s = -1.0
            else: continue
            if prev_sign != 0.0:
                pairs += 1
                if s == prev_sign: same += 1
            prev_sign = s
        if ok:
            out[i] = (same/pairs) if pairs > 0 else np.nan
    return out

@njit(cache=True)
def up_ratio_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w, T):
        up = 0; down = 0; ok = True
        for k in range(i-w+1, i+1):
            if (not np.isfinite(x[k])) or (not np.isfinite(x[k-1])):
                ok = False; break
            d = x[k]-x[k-1]
            if d > 0.0: up += 1
            elif d < 0.0: down += 1
        if ok:
            nz = up + down
            out[i] = (up/nz) if nz > 0 else 0.5
    return out

@njit(cache=True)
def seasonal_adjust_vec(x, period):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(period, T):
        if not np.isfinite(x[i]):
            continue
        s = 0.0; cnt = 0
        j = i - period
        while j >= 0:
            if np.isfinite(x[j]):
                s += x[j]; cnt += 1
            j -= period
        if cnt > 0:
            m = s/cnt
            if m != 0.0:
                out[i] = x[i]/m - 1.0
    return out

@njit(cache=True)
def kalman_level_vec(x, q, r):
    T = x.shape[0]; out = np.full(T, np.nan)
    have = False; state = 0.0; P = 0.0; poisoned = False
    for i in range(T):
        v = x[i]
        if not np.isfinite(v):
            if have: poisoned = True
            continue
        if poisoned: continue
        if not have:
            have = True; state = v; P = 0.0; out[i] = state; continue
        Ppred = P + q
        K = Ppred/(Ppred + r)
        state = state + K*(v - state)
        P = (1.0-K)*Ppred
        out[i] = state
    return out

@njit(cache=True)
def ts_rank_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        cur = x[i]
        if not np.isfinite(cur): continue
        less = 0; eq = 0; ok = True
        s = i-w+1
        for k in range(s, i+1):
            v = x[k]
            if not np.isfinite(v): ok = False; break
            if v < cur: less += 1
            elif v == cur: eq += 1
        if ok:
            out[i] = (less + 0.5*eq)/w
    return out

@njit(cache=True)
def ts_zscore_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        s = i-w+1
        m = _mean(x, s, i)
        va = _var(x, s, i, 1)
        if np.isfinite(m) and va > 0.0 and np.isfinite(x[i]):
            out[i] = (x[i]-m)/np.sqrt(va)
    return out

@njit(cache=True)
def ts_robust_z_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        med, mad = _median_mad(x, i-w+1, i)
        if np.isfinite(med) and mad > 0.0 and np.isfinite(x[i]):
            out[i] = (x[i]-med)/(1.4826*mad)
    return out

@njit(cache=True)
def range_position_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        mn = np.inf; mx = -np.inf; ok = True
        for k in range(i-w+1, i+1):
            v = x[k]
            if not np.isfinite(v): ok = False; break
            if v < mn: mn = v
            if v > mx: mx = v
        if ok:
            out[i] = 0.5 if mx == mn else (x[i]-mn)/(mx-mn)
    return out

@njit(cache=True)
def dist_high_pct_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        mx = -np.inf; ok = True
        for k in range(i-w+1, i+1):
            v = x[k]
            if not np.isfinite(v): ok = False; break
            if v > mx: mx = v
        if ok and mx != 0.0:
            out[i] = x[i]/mx - 1.0
    return out

@njit(cache=True)
def deviation_pct_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    m = roll_mean_vec(x, w)
    for i in range(T):
        if np.isfinite(x[i]) and np.isfinite(m[i]) and m[i] != 0.0:
            out[i] = x[i]/m[i] - 1.0
    return out

@njit(cache=True)
def minmax_vec(x, w):
    return range_position_vec(x, w)

@njit(cache=True)
def winsorize_ts_vec(x, lo_q, hi_q, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i): continue
        a = np.empty(w)
        for j in range(w): a[j] = x[s+j]
        a = np.sort(a)
        lo = _quantile_sorted(a, w, lo_q); hi = _quantile_sorted(a, w, hi_q)
        v = x[i]
        if v < lo: v = lo
        if v > hi: v = hi
        out[i] = v
    return out

@njit(cache=True)
def ts_normal_score_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        cur = x[i]
        if not np.isfinite(cur): continue
        less = 0; eq = 0; ok = True
        for k in range(i-w+1, i+1):
            v = x[k]
            if not np.isfinite(v): ok = False; break
            if v < cur: less += 1
            elif v == cur: eq += 1
        if ok:
            p = (less + 0.5*eq)/w
            out[i] = _norm_ppf(p)
    return out

@njit(cache=True)
def ts_bin_vec(x, w, k):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        if not np.isfinite(x[i]): continue
        s = i-w+1
        if not _window_ok(x, s, i): continue
        a = np.empty(w)
        for j in range(w): a[j] = x[s+j]
        a = np.sort(a)
        b = 0
        cur = x[i]
        for j in range(1, k):
            th = _quantile_sorted(a, w, j/k)
            if cur > th: b = j
        out[i] = b
    return out

@njit(cache=True)
def ts_cv_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        s = i-w+1
        m = _mean(x, s, i); va = _var(x, s, i, 1)
        if np.isfinite(m) and va >= 0.0 and m != 0.0:
            out[i] = np.sqrt(va)/abs(m)
    return out

@njit(cache=True)
def upside_std_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        s = i-w+1; ss = 0.0; ok = True
        for k in range(s, i+1):
            v = x[k]
            if not np.isfinite(v): ok = False; break
            d = v if v > 0.0 else 0.0
            ss += d*d
        if ok: out[i] = np.sqrt(ss/w)
    return out

@njit(cache=True)
def downside_std_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        s = i-w+1; ss = 0.0; ok = True
        for k in range(s, i+1):
            v = x[k]
            if not np.isfinite(v): ok = False; break
            d = v if v < 0.0 else 0.0
            ss += d*d
        if ok: out[i] = np.sqrt(ss/w)
    return out

@njit(cache=True)
def tail_contrib_vec(x, w, q):
    T = x.shape[0]; out = np.full(T, np.nan)
    kk = int(np.floor(q*w))
    if kk < 1: kk = 1
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i): continue
        total = 0.0
        a = np.empty(w)
        for j in range(w):
            v = abs(x[s+j]); a[j] = v; total += v
        if total == 0.0: continue
        a = np.sort(a)
        ss = 0.0
        for j in range(kk):
            ss += a[w-1-j]
        out[i] = ss/total
    return out

@njit(cache=True)
def skew_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    if w < 3: return out
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i): continue
        m = _mean_nonan(x, s, i)
        s2 = 0.0; s3 = 0.0
        for k in range(s, i+1):
            d = x[k]-m
            dd = d*d
            s2 += dd; s3 += dd*d
        if not (s2 > 0.0): continue
        m2 = s2/w
        g1 = (s3/w)/np.power(m2, 1.5)
        out[i] = np.sqrt(w*(w-1))/(w-2)*g1
    return out

@njit(cache=True)
def kurt_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    if w < 4: return out
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i): continue
        m = _mean_nonan(x, s, i)
        s2 = 0.0; s4 = 0.0
        for k in range(s, i+1):
            d = x[k]-m; d2 = d*d
            s2 += d2; s4 += d2*d2
        if not (s2 > 0.0): continue
        m2 = s2/w
        g2 = (s4/w)/(m2*m2) - 3.0
        out[i] = (w-1)/((w-2)*(w-3))*((w+1)*g2 + 6.0)
    return out

@njit(cache=True)
def std_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        v = _var(x, i-w+1, i, 1)
        if v >= 0.0:
            out[i] = np.sqrt(v)
    return out

@njit(cache=True)
def log1p_vec(x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v) and v > -1.0:
            out[i] = np.log1p(v)
    return out

@njit(cache=True)
def sign_amp_vec(x, p):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v):
            s = 0.0
            if v > 0.0: s = 1.0
            elif v < 0.0: s = -1.0
            out[i] = s*np.power(abs(v), p)
    return out

@njit(cache=True)
def signed_log_vec(x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v):
            s = 0.0
            if v > 0.0: s = 1.0
            elif v < 0.0: s = -1.0
            out[i] = s*np.log1p(abs(v))
    return out

@njit(cache=True)
def clip_vec(x, lo, hi):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v):
            if v < lo: v = lo
            if v > hi: v = hi
            out[i] = v
    return out

@njit(cache=True)
def sign_vec(x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v):
            out[i] = 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)
    return out

@njit(cache=True)
def tanh_vec(x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v): out[i] = np.tanh(v)
    return out

@njit(cache=True)
def threshold_vec(x, th):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v): out[i] = 1.0 if v > th else 0.0
    return out

@njit(cache=True)
def safe_div_vec(a, b):
    T = a.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        x = a[i]; y = b[i]
        if np.isfinite(x) and np.isfinite(y) and y != 0.0:
            out[i] = x/y
    return out

@njit(cache=True)
def sub_vec(a, b):
    T = a.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(a[i]) and np.isfinite(b[i]): out[i] = a[i]-b[i]
    return out

@njit(cache=True)
def mul_vec(a, b):
    T = a.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(a[i]) and np.isfinite(b[i]): out[i] = a[i]*b[i]
    return out

@njit(cache=True)
def wavg2_vec(a, b):
    T = a.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        if np.isfinite(a[i]) and np.isfinite(b[i]): out[i] = 0.5*a[i] + 0.5*b[i]
    return out

@njit(cache=True)
def pca2_vec(a, b, w):
    T = a.shape[0]; out = np.full(T, np.nan)
    buf_a = np.empty(w); buf_b = np.empty(w)
    for i in range(w-1, T):
        st = i-w+1
        # pass 1: means of a,b (two interleaved Neumaier accumulators, identical per-variable order)
        sa=0.0; ca=0.0; sb=0.0; cb=0.0; ok=True
        for j in range(st, i+1):
            va0=a[j]; vb0=b[j]
            if (not np.isfinite(va0)) or (not np.isfinite(vb0)):
                ok=False; break
            ta=sa+va0
            if abs(sa)>=abs(va0): ca += (sa-ta)+va0
            else: ca += (va0-ta)+sa
            sa=ta
            tb=sb+vb0
            if abs(sb)>=abs(vb0): cb += (sb-tb)+vb0
            else: cb += (vb0-tb)+sb
            sb=tb
        if not ok:
            continue
        ma=(sa+ca)/w; mb=(sb+cb)/w
        # pass 2: variances (ddof=1) using compensated squared deviations
        ssa=0.0; cca=0.0; ssb=0.0; ccb=0.0
        for j in range(st, i+1):
            da=a[j]-ma; sqa=da*da
            ta=ssa+sqa
            if abs(ssa)>=abs(sqa): cca += (ssa-ta)+sqa
            else: cca += (sqa-ta)+ssa
            ssa=ta
            db=b[j]-mb; sqb=db*db
            tb=ssb+sqb
            if abs(ssb)>=abs(sqb): ccb += (ssb-tb)+sqb
            else: ccb += (sqb-tb)+ssb
            ssb=tb
        va=(ssa+cca)/(w-1); vb=(ssb+ccb)/(w-1)
        if va < 0.0 and va > -1e-15: va=0.0
        if vb < 0.0 and vb > -1e-15: vb=0.0
        if not (va >= 0.0 and vb >= 0.0):
            continue
        sda=np.sqrt(va); sdb=np.sqrt(vb)
        if not (sda > 0.0 and sdb > 0.0):
            continue
        # pass 3: standardized series
        for j in range(w):
            buf_a[j]=(a[st+j]-ma)/sda
            buf_b[j]=(b[st+j]-mb)/sdb
        # pass 4: means of standardized series (Neumaier, zero-ish)
        la=0.0; cla=0.0; lb=0.0; clb=0.0
        for j in range(w):
            v=buf_a[j]; tt=la+v
            if abs(la)>=abs(v): cla += (la-tt)+v
            else: cla += (v-tt)+la
            la=tt
            v=buf_b[j]; tt=lb+v
            if abs(lb)>=abs(v): clb += (lb-tt)+v
            else: clb += (v-tt)+lb
            lb=tt
        la=(la+cla)/w; lb=(lb+clb)/w
        # pass 5: covariance matrix
        caa=0.0; cbb=0.0; cab=0.0
        for j in range(w):
            da=buf_a[j]-la; db=buf_b[j]-lb
            caa += da*da; cbb += db*db; cab += da*db
        caa /= (w-1); cbb /= (w-1); cab /= (w-1)
        a00=caa; a01=cab; a10=cab; a11=cbb
        v00=1.0; v01=0.0; v10=0.0; v11=1.0
        for _ in range(100):
            off=a01*a01 + a10*a10
            if off < 1e-28:
                break
            if abs(a01) >= 1e-18:
                theta=(a11-a00)/(2.0*a01)
                if theta==0.0: theta_sign=1.0
                elif theta>0.0: theta_sign=1.0
                else: theta_sign=-1.0
                tt=theta_sign/(abs(theta)+np.sqrt(theta*theta+1.0))
                cc=1.0/np.sqrt(tt*tt+1.0); sn=tt*cc
                old00=a00; old01=a01; old10=a10; old11=a11
                a00=cc*old00-sn*old01; a10=cc*old10-sn*old11
                a01=sn*old00+cc*old01; a11=sn*old10+cc*old11
                old00=a00; old01=a01; old10=a10; old11=a11
                a00=cc*old00-sn*old10; a10=sn*old00+cc*old10
                a01=cc*old01-sn*old11; a11=sn*old01+cc*old11
                old00=v00; old01=v01; old10=v10; old11=v11
                v00=cc*old00-sn*old01; v10=cc*old10-sn*old11
                v01=sn*old00+cc*old01; v11=sn*old10+cc*old11
        if a00 >= a11:
            value=a00; vec0=v00; vec1=v10
        else:
            value=a11; vec0=v01; vec1=v11
        if not (value > 0.0):
            continue
        sm=vec0+vec1
        if sm < 0.0 or (sm == 0.0 and vec0 < 0.0):
            vec0=-vec0; vec1=-vec1
        out[i]=vec0*((a[i]-ma)/sda)+vec1*((b[i]-mb)/sdb)
    return out

@njit(cache=True)
def ifelse_mask_vec(cond, x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        c = cond[i]
        if not np.isfinite(c):
            out[i] = np.nan
        elif c != 0.0:
            out[i] = x[i]
        else:
            out[i] = 0.0
    return out

@njit(cache=True)
def ifelse_pos_vec(x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        c = x[i]
        if not np.isfinite(c):
            out[i] = np.nan
        elif c > 0.0:
            out[i] = c
        else:
            out[i] = -0.5*c
    return out

@njit(cache=True)
def amped_sat_vec(x):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(T):
        v = x[i]
        if np.isfinite(v):
            out[i] = v/(1.0 + abs(v))
    return out

# ----------------------------------------------------------------------------- option dispatchers
@njit(cache=True)
def apply_B(code, x, k, cal_idx):
    # code 0=none/identity; 1..20 = B01..B20
    if code <= 1:
        return x.copy()
    if code == 2:
        return diff_vec(x, 1)
    if code == 3:
        return pct_change_vec(x, k)
    if code == 4:
        return cal_pct_change_vec(x, cal_idx)
    if code == 5:
        d = diff_vec(x, 1)
        return diff_vec(d, 1)
    if code == 6:
        return slope_vec(x, k)
    if code == 7:
        return r2_vec(x, k)
    if code == 8:
        return direction_consistency_vec(x, k)
    if code == 9:
        return streak_vec(x, k)
    if code == 10:
        return up_ratio_vec(x, k)
    if code == 11:
        return delay_vec(x, k)
    if code == 12:
        h = k/2.0
        alpha = 1.0 - np.power(2.0, -1.0/h)
        return ema_seed_vec(x, alpha)
    if code == 13:
        return sma_vec(x, k)
    if code == 14:
        return ema_vec(x, k)
    if code == 15:
        return wma_vec(x, k)
    if code == 16:
        return hplain_mean_w(x, 5, k)
    if code == 17:
        return cycle_vec(x, k)
    if code == 18:
        return seasonal_adjust_vec(x, k)
    if code == 19:
        alpha = 2.0/(k+1.0)
        ee = int(np.floor(np.log10(alpha)))
        sc = np.power(10.0, 5 - ee)
        alpha = np.round(alpha*sc)/sc
        return kalman_level_vec(x, alpha, 1.0)
    if code == 20:
        m = sma_vec(x, k)
        T = x.shape[0]; out = np.full(T, np.nan)
        for i in range(T):
            if np.isfinite(x[i]) and np.isfinite(m[i]): out[i] = x[i]-m[i]
        return out
    return x.copy()

@njit(cache=True)
def apply_C(code, x, k, cal_idx):
    # 0 none, 1..8 C01..C08
    if code == 0 or code == 8:
        return x.copy()
    if code == 1:
        return ts_rank_vec(x, k)
    if code == 2:
        return ts_zscore_vec(x, k)
    if code == 3:
        return range_position_vec(x, k)
    if code == 4:
        return dist_high_pct_vec(x, k)
    if code == 5:
        return deviation_pct_vec(x, k)
    if code == 6:
        return cal_diff_vec(x, cal_idx)
    if code == 7:
        return residual_vec(x, k)
    return x.copy()

@njit(cache=True)
def apply_D(code, x, k):
    # 0 none, 1..12 D01..D12
    if code == 0 or code == 1:
        return x.copy()
    if code == 2:
        return minmax_vec(x, k)
    if code == 3:
        return log1p_vec(x)
    if code == 4:
        return sign_amp_vec(x, 0.5)
    if code == 5:
        return signed_log_vec(x)
    if code == 6:
        return winsorize_ts_vec(x, 0.05, 0.95, k)
    if code == 7:
        return clip_vec(x, -3.0, 3.0)
    if code == 8:
        return ts_robust_z_vec(x, k)
    if code == 9:
        return ts_rank_vec(x, k)
    if code == 10:
        return ts_rank_vec(x, k)
    if code == 11:
        return ts_normal_score_vec(x, k)
    if code == 12:
        return ts_bin_vec(x, k, 4)
    return x.copy()

@njit(cache=True)
def apply_E(code, x, k):
    # 0 none, 1..8 E01..E08
    if code == 0:
        return x.copy()
    if code == 1:
        return sma_vec(x, k)
    if code == 2:
        return std_vec(x, k)
    if code == 3:
        return ts_cv_vec(x, k)
    if code == 4:
        u = upside_std_vec(x, k); d = downside_std_vec(x, k)
        T = x.shape[0]; out = np.full(T, np.nan)
        for i in range(T):
            if np.isfinite(u[i]) and np.isfinite(d[i]): out[i] = u[i]-d[i]
        return out
    if code == 5:
        return skew_vec(x, k)
    if code == 6:
        return kurt_vec(x, k)
    if code == 7:
        return tail_contrib_vec(x, k, 0.1)
    if code == 8:
        m = sma_vec(x, k); s = std_vec(x, k)
        T = x.shape[0]; out = np.full(T, np.nan)
        for i in range(T):
            if np.isfinite(m[i]) and np.isfinite(s[i]) and s[i] != 0.0:
                out[i] = m[i]/s[i]
        return out
    return x.copy()

@njit(cache=True)
def apply_F(code, x, k, ref, uptrend_mask):
    # 0 none, 1..12 F01..F12
    if code == 0 or code == 1:
        return x.copy()
    if code == 2:
        return safe_div_vec(x, ref)
    if code == 3:
        return sub_vec(x, ref)
    if code == 4:
        return mul_vec(x, ref)
    if code == 5:
        return wavg2_vec(x, ref)
    if code == 6:
        return pca2_vec(x, ref, k)
    if code == 7:
        return ifelse_mask_vec(uptrend_mask, x)
    if code == 8:
        return tanh_vec(x)
    if code == 9:
        return ifelse_pos_vec(x)
    if code == 10:
        return amped_sat_vec(x)
    if code == 11:
        return threshold_vec(x, 0.0)
    if code == 12:
        return sign_vec(x)
    return x.copy()
