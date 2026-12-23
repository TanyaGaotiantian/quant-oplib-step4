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
    if n <= 0 or not _all_finite(x,s,e):
        return np.nan
    total = _neumaier_nonan(x,s,e)
    if np.isfinite(total):
        return total/n
    values = x[s:e+1]
    scale = np.max(np.abs(values))
    return (_neumaier_nonan(values/scale,0,n-1)/n)*scale


@njit(cache=True)
def _center(x, s, e):
    n = e-s+1
    centered = np.full(n, np.nan)
    anchor = x[s]
    height, spread = 0.0, 0.0
    for i in range(s,e+1):
        if not np.isfinite(x[i]):
            return centered, 0
        height = max(height,abs(x[i]))
        spread = max(spread,abs(x[i]-anchor))
    overflow = not np.isfinite(spread)
    scale_from = height if overflow else spread
    exponent = min(1023, int(np.floor(np.log2(scale_from)))) if scale_from > 0 else 0
    scale = math.ldexp(1.0,exponent)
    for i in range(n):
        centered[i] = x[s+i]/scale-anchor/scale if overflow else (x[s+i]-anchor)/scale
    mean = _neumaier_nonan(centered,0,n-1)/n
    for i in range(n):
        centered[i] -= mean
    return centered, exponent


@njit(cache=True)
def _var(x, s, e, ddof):
    n = e-s+1
    if n <= ddof:
        return np.nan
    samples, exponent = _center(x,s,e)
    return math.ldexp(_neumaier_nonan(samples*samples,0,n-1)/(n-ddof),2*exponent)


@njit(cache=True)
def _std(x, s, e):
    n = e-s+1
    if n < 2:
        return np.nan
    samples, exponent = _center(x,s,e)
    return math.ldexp(np.sqrt(_neumaier_nonan(samples*samples,0,n-1)/(n-1)),exponent)


@njit(cache=True)
def _blend(previous,current,weight):
    if weight == 1.0:
        return current
    if weight == 0.0 or previous == current:
        return previous
    delta = current-previous
    if np.isfinite(delta) and np.sign(previous) == np.sign(current):
        return previous+weight*delta
    return (1.0-weight)*previous+weight*current


@njit(cache=True)
def _return(value,base):
    if not (np.isfinite(value) and np.isfinite(base)) or base == 0.0:
        return np.nan
    delta=value-base
    return delta/base if np.isfinite(delta) else value/base-1.0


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
def _erfc_tail_denominator(x):
    f, numerator, denominator = x, x, 0.0
    for i in range(1,200):
        coefficient = i/2.0
        denominator = 1.0/(x+coefficient*denominator)
        numerator = x+coefficient/numerator
        delta = numerator*denominator
        f *= delta
        if abs(delta-1.0)<1e-16:
            break
    return f


@njit(cache=True)
def _norm_ppf(p):
    if np.isnan(p) or p < 0.0 or p > 1.0:
        return np.nan
    if p == 0.0:
        return -np.inf
    if p == 1.0:
        return np.inf
    reflected = p > 0.5
    if reflected:
        p = 1.0-p
    a0=-3.969683028665376e+01; a1=2.209460984245205e+02; a2=-2.759285104469687e+02
    a3=1.383577518672690e+02; a4=-3.066479806614716e+01; a5=2.506628277459239e+00
    b0=-5.447609879822406e+01; b1=1.615858368580409e+02; b2=-1.556989798598866e+02
    b3=6.680131188771972e+01; b4=-1.328068155288572e+01
    c0=-7.784894002430293e-03; c1=-3.223964580411365e-01; c2=-2.400758277161838e+00
    c3=-2.549732539343734e+00; c4=4.374664141464968e+00; c5=2.938163982698783e+00
    d0=7.784695709041462e-03; d1=3.224671290700398e-01; d2=2.445134137142996e+00; d3=3.754408661907416e+00
    plow=0.02425
    if p < plow:
        q = np.sqrt(-2.0*np.log(p))
        x = (((((c0*q+c1)*q+c2)*q+c3)*q+c4)*q+c5)/((((d0*q+d1)*q+d2)*q+d3)*q+1.0)
    else:
        q = p - 0.5; r = q*q
        x = (((((a0*r+a1)*r+a2)*r+a3)*r+a4)*r+a5)*q/(((((b0*r+b1)*r+b2)*r+b3)*r+b4)*r+1.0)
    # Use the log CDF and CDF/density ratio in the far tail.
    for _ in range(2):
        if x < -8.0:
            f = _erfc_tail_denominator(-x/np.sqrt(2.0))
            log_cdf = -0.5*x*x-np.log(2.0*np.sqrt(np.pi)*f)
            u = -np.expm1(np.log(p)-log_cdf)/(np.sqrt(2.0)*f)
        else:
            e = 0.5*math.erfc(-x/np.sqrt(2.0)) - p
            u = e*np.sqrt(2.0*np.pi)*np.exp(0.5*x*x)
        x = x - u/(1.0 + 0.5*x*u)
    return -x if reflected else x

@njit(cache=True)
def _median_sorted(sorted_arr, n):
    if n <= 0:
        return np.nan
    mid = n // 2
    if n % 2 == 1:
        return sorted_arr[mid]
    return _blend(sorted_arr[mid-1],sorted_arr[mid],0.5)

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
    return _blend(sorted_arr[lo],sorted_arr[hi],pos-lo)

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
            out[i] = _return(a,b)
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
            out[i] = _return(x[i],l[i])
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
def _smooth_vec(x, w, alpha):
    out = np.full(x.shape[0], np.nan)
    count = 0
    state = np.nan
    for i in range(x.shape[0]):
        v = x[i]
        if not np.isfinite(v):
            count = 0
            state = np.nan
            continue
        if count < w:
            count += 1
            if count < w:
                continue
            state = v if w == 1 else _mean(x, i-w+1, i)
        else:
            state = _blend(state,v,alpha)
        if np.isfinite(state):
            out[i] = state
    return out

@njit(cache=True)
def ema_vec(x, w):
    if w <= 0:
        return np.full(x.shape[0], np.nan)
    return _smooth_vec(x, w, 2.0/(w+1.0))

@njit(cache=True)
def ema_seed_vec(x, alpha):
    return _smooth_vec(x, 1, alpha)

@njit(cache=True)
def wma_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    if T < w:
        return out
    weights = np.arange(1,w+1)/w
    denominator = _neumaier_nonan(weights,0,w-1)
    for i in range(w-1, T):
        samples = x[i-w+1:i+1]
        if not _all_finite(samples,0,w-1):
            continue
        numerator = _neumaier_nonan(samples*weights,0,w-1)
        if np.isfinite(numerator):
            out[i] = numerator/denominator
        else:
            scale = np.max(np.abs(samples))
            out[i] = (_neumaier_nonan((samples/scale)*weights,0,w-1)/denominator)*scale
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
def _linear_time(x,w,statistic):
    T = x.shape[0]
    out = np.full(T,np.nan)
    if w < 2 or w > T:
        return out
    time, time_exponent = _center(np.arange(w,dtype=np.float64),0,w-1)
    sxx = _neumaier_nonan(time*time,0,w-1)
    for t in range(w-1,T):
        if not _window_ok(x,t-w+1,t):
            continue
        values, exponent = _center(x,t-w+1,t)
        normalized_slope = _neumaier_nonan(time*values,0,w-1)/sxx
        if statistic == 0:
            out[t] = math.ldexp(normalized_slope,exponent-time_exponent)
        else:
            residuals = values-normalized_slope*time
            if statistic == 1:
                syy = _neumaier_nonan(values*values,0,w-1)
                sse = _neumaier_nonan(residuals*residuals,0,w-1)
                out[t] = max(0.0,min(1.0,1.0-sse/syy)) if syy > 0.0 else 0.0
            else:
                residual = math.ldexp(residuals[-1],exponent)
                out[t] = residual if statistic == 2 else x[t]-residual
    return out


@njit(cache=True)
def slope_vec(x,w):
    return _linear_time(x,w,0)


@njit(cache=True)
def r2_vec(x,w):
    return _linear_time(x,w,1)


@njit(cache=True)
def residual_vec(x,w):
    return _linear_time(x,w,2)


@njit(cache=True)
def trend_vec(x,w):
    return _linear_time(x,w,3)


@njit(cache=True)
def cycle_vec(x,w):
    return residual_vec(x,w)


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
                out[i] = _return(x[i],m)
    return out

@njit(cache=True)
def kalman_level_vec(x, q, r):
    T = x.shape[0]; out = np.full(T, np.nan)
    have = False; state = 0.0; P = 0.0
    for i in range(T):
        v = x[i]
        if not np.isfinite(v):
            have = False
            continue
        if not have:
            have = True; state = v; P = 0.0; out[i] = state; continue
        scale = max(P,q,r)
        pred = P/scale+q/scale
        K = pred/(pred+r/scale)
        state = _blend(state,v,K)
        P = K*r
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
    for i in range(w-1,T):
        values, _ = _center(x,i-w+1,i)
        sd=np.sqrt(_neumaier_nonan(values*values,0,w-1)/(w-1))
        if sd > 0.0:
            out[i]=values[-1]/sd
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
            out[i] = _return(x[i],mx)
    return out

@njit(cache=True)
def deviation_pct_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    m = roll_mean_vec(x, w)
    for i in range(T):
        if np.isfinite(x[i]) and np.isfinite(m[i]) and m[i] != 0.0:
            out[i] = _return(x[i],m[i])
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
        m = _mean(x, s, i)
        if np.isfinite(m) and m != 0.0:
            out[i] = _std(x,s,i)/abs(m)
    return out

@njit(cache=True)
def _semideviation(x,w,sign):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1, T):
        s = i-w+1
        if not _all_finite(x,s,i):
            continue
        samples = np.maximum(0.0, sign*x[s:i+1])
        scale = np.max(samples)
        if scale == 0.0:
            out[i] = 0.0
        else:
            normalized = samples/scale
            out[i] = np.sqrt(_neumaier_nonan(normalized*normalized,0,w-1)/w)*scale
    return out

@njit(cache=True)
def upside_std_vec(x, w):
    return _semideviation(x,w,1.0)

@njit(cache=True)
def downside_std_vec(x, w):
    return _semideviation(x,w,-1.0)

@njit(cache=True)
def tail_contrib_vec(x, w, q):
    T = x.shape[0]; out = np.full(T, np.nan)
    kk = int(np.floor(q*w))
    if kk < 1: kk = 1
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i): continue
        a = np.abs(x[s:i+1])
        scale = np.max(a)
        if scale == 0.0: continue
        a = a/scale
        total = _neumaier_nonan(a,0,w-1)
        a = np.sort(a)
        out[i] = _neumaier_nonan(a,w-kk,w-1)/total
    return out

@njit(cache=True)
def skew_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    if w < 3: return out
    for i in range(w-1, T):
        s = i-w+1
        if not _window_ok(x, s, i): continue
        samples, _ = _center(x,s,i)
        square = samples*samples
        s2 = _neumaier_nonan(square,0,w-1)
        s3 = _neumaier_nonan(square*samples,0,w-1)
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
        samples, _ = _center(x,s,i)
        square = samples*samples
        s2 = _neumaier_nonan(square,0,w-1)
        s4 = _neumaier_nonan(square*square,0,w-1)
        if not (s2 > 0.0): continue
        m2 = s2/w
        g2 = (s4/w)/(m2*m2) - 3.0
        out[i] = (w-1)/((w-2)*(w-3))*((w+1)*g2 + 6.0)
    return out

@njit(cache=True)
def std_vec(x, w):
    T = x.shape[0]; out = np.full(T, np.nan)
    for i in range(w-1,T):
        out[i]=_std(x,i-w+1,i)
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
    T = a.shape[0]
    out = np.full(T,np.nan)
    for i in range(w-1,T):
        x, _ = _center(a,i-w+1,i)
        y, _ = _center(b,i-w+1,i)
        xx=_neumaier_nonan(x*x,0,w-1)
        yy=_neumaier_nonan(y*y,0,w-1)
        if not (xx > 0.0 and yy > 0.0):
            continue
        r=_neumaier_nonan(x*y,0,w-1)/np.sqrt(xx*yy)
        if abs(r) > np.finfo(np.float64).eps*w:
            zx=x[-1]/np.sqrt(xx/(w-1))
            zy=y[-1]/np.sqrt(yy/(w-1))
            out[i]=(zx+np.sign(r)*zy)/np.sqrt(2.0)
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
        alpha = -np.expm1(-math.log(2.0)/h)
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
