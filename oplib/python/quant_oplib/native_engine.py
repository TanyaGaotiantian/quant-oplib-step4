#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Numba full-traversal chunk engine (same signal/backtest rules as环节一/附件0b).

This module is an acceleration backend for quant-oplib:
- factor transforms: native_backend (parity-tested against Node ops)
- signal/backtest: port of the user-confirmed Q-04/Q-05 kernels (roll_rank, state_pos, pnl,
  walk-forward yearly window/direction selection, metrics, holding, NW t)
- prefix caching: within each lexicographic (B,C,D,E,F) chunk, B/C/D/E prefix arrays are computed
  once per (B,C,D,E) group and reused across F variants.
"""
import numpy as np
from numba import njit
from . import native_backend as NB

WINDOWS = np.array([5,10,20,30,50,60,100,120,200,252], dtype=np.int64)
# uses_w flags by option code (0 = None / not selected)
B_USES = np.array([False,False,False,True,False,False,True,True,True,True,True,True,True,True,True,True,True,True,True,True,True])
C_USES = np.array([False,True,True,True,True,True,False,True,False])
D_USES = np.array([False,False,True,False,False,False,True,False,True,True,True,True,True])
E_USES = np.array([False,True,True,True,True,True,True,True,True])
F_USES = np.array([False,False,False,False,False,False,True,True,False,False,False,False,False])

@njit(cache=True)
def roll_rank(x, w):
    n = x.shape[0]
    out = np.full(n, np.nan)
    idx = np.argsort(x)
    rank = np.empty(n, np.int64)
    for i in range(n):
        rank[idx[i]] = i
    tree = np.zeros(n + 1, np.int64)
    cnt = 0
    for t in range(n):
        if np.isfinite(x[t]):
            i = rank[t] + 1
            while i <= n:
                tree[i] += 1
                i += i & -i
            cnt += 1
        if t >= w:
            j = t - w
            if np.isfinite(x[j]):
                i = rank[j] + 1
                while i <= n:
                    tree[i] -= 1
                    i += i & -i
                cnt -= 1
        if cnt >= 30 and np.isfinite(x[t]):
            s = 0
            i = rank[t] + 1
            while i > 0:
                s += tree[i]
                i -= i & -i
            out[t] = s / cnt
    return out


@njit(cache=True)
def roll_rank_into(x, w, rank_buf, tree_buf, out):
    n = x.shape[0]
    idx = np.argsort(x)
    for i in range(n):
        rank_buf[idx[i]] = i
    for i in range(n + 1):
        tree_buf[i] = 0
    cnt = 0
    for t in range(n):
        if np.isfinite(x[t]):
            i = rank_buf[t] + 1
            while i <= n:
                tree_buf[i] += 1
                i += i & -i
            cnt += 1
        if t >= w:
            j = t - w
            if np.isfinite(x[j]):
                i = rank_buf[j] + 1
                while i <= n:
                    tree_buf[i] -= 1
                    i += i & -i
                cnt -= 1
        if cnt >= 30 and np.isfinite(x[t]):
            ss = 0
            i = rank_buf[t] + 1
            while i > 0:
                ss += tree_buf[i]
                i -= i & -i
            out[t] = ss / cnt
        else:
            out[t] = np.nan
    return out

@njit(cache=True)
def state_pos(p, qlo=0.20, qhi=0.80):
    n = p.shape[0]
    w = np.zeros(n, np.int8)
    st = 0
    for i in range(n):
        f = p[i]
        if not np.isfinite(f):
            st = 0; w[i] = 0; continue
        if st == 0:
            if f >= qhi: st = 1
            elif f <= qlo: st = -1
        elif st == 1:
            if f <= qlo: st = -1
            elif f < 0.5: st = 0
        else:
            if f >= qhi: st = 1
            elif f > 0.5: st = 0
        w[i] = st
    out = np.zeros(n, np.int8)
    out[1:] = w[:-1]
    return out

@njit(cache=True)
def state_pos_into(p, out, qlo=0.20, qhi=0.80):
    n = p.shape[0]
    st = 0
    out[0] = 0
    for i in range(n):
        f = p[i]
        if not np.isfinite(f):
            st = 0
        elif st == 0:
            if f >= qhi: st = 1
            elif f <= qlo: st = -1
        elif st == 1:
            if f <= qlo: st = -1
            elif f < 0.5: st = 0
        else:
            if f >= qhi: st = 1
            elif f > 0.5: st = 0
        if i + 1 < n:
            out[i+1] = st
    # out[0] should be 0 (old out[1:]=w[:-1])
    if n > 0:
        out[0] = 0
    return out

@njit(cache=True)
def pnl_into(w, r1, r2, cost, a, c):
    n = w.shape[0]
    a[0] = 0.0; c[0] = 0.0
    prev = 0.0
    for t in range(1, n):
        d = abs(w[t] - prev)
        if d < 0.05: d = 0.0
        c[t] = d * cost
        a[t] = w[t-1]*r1[t] + w[t]*r2[t]
        prev = w[t]
    return a, c

@njit(cache=True)
def pnl(w, r1, r2, cost):
    n = w.shape[0]
    a = np.zeros(n); c = np.zeros(n)
    prev = 0.0
    for t in range(1, n):
        d = abs(w[t] - prev)
        if d < 0.05: d = 0.0
        c[t] = d * cost
        a[t] = w[t-1]*r1[t] + w[t]*r2[t]
        prev = w[t]
    return a, c

@njit(cache=True)
def holding(w, i0):
    n = w.shape[0]
    first = -1
    for i in range(i0, n):
        if w[i] != 0:
            first = i; break
    if first < 0:
        return 0,0,0,0,0,0.0,0.0
    days = n - first
    segs = 0; last = -9; days_nz = 0; segs_nz = 0; entries = 0; prev = 0
    for i in range(i0, n):
        xx = w[i]
        if xx != last:
            segs += 1; last = xx
        if xx != 0:
            days_nz += 1
            if prev == 0 or ((xx > 0) != (prev > 0)):
                segs_nz += 1
        if i >= first and xx != 0 and (prev == 0 or ((xx > 0) != (prev > 0))):
            entries += 1
        prev = xx
    ha = days / segs if segs else 0.0
    hn = days_nz / segs_nz if segs_nz else 0.0
    return days, segs, segs_nz, days_nz, entries, ha, hn

@njit(cache=True)
def nw_t(x, lag):
    n = x.shape[0]
    mu = 0.0; m = 0
    for i in range(n):
        if np.isfinite(x[i]):
            mu += x[i]; m += 1
    if m < 50:
        return 0.0
    mu /= m
    g0 = 0.0
    for i in range(n):
        if np.isfinite(x[i]):
            g0 += (x[i]-mu)**2
    g0 /= m
    s = g0
    for k in range(1, lag+1):
        gk = 0.0
        for i in range(k, n):
            if np.isfinite(x[i]) and np.isfinite(x[i-k]):
                gk += (x[i]-mu)*(x[i-k]-mu)
        gk /= m
        s += 2.0*(1.0 - k/(lag+1.0))*gk
    se = np.sqrt(max(s, 1e-18)/m)
    return mu/se

@njit(cache=True)
def metrics_kernel(ret, w, bench, i0, ann=252):
    n = ret.shape[0]
    m = 0; mean = 0.0; nav = 1.0; peak = 1.0; mdd = 0.0; wins = 0; nz = 0
    for i in range(i0, n):
        r = ret[i]
        if not np.isfinite(r): continue
        m += 1; mean += r; nav *= (1.0 + r)
        if nav > peak: peak = nav
        dd = nav/peak - 1.0
        if dd < mdd: mdd = dd
    if m < 100 or nav <= 0:
        return -9.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    mean /= m
    var = 0.0
    for i in range(i0, n):
        r = ret[i]
        if np.isfinite(r): var += (r-mean)**2
    var /= (m-1)
    vol = np.sqrt(var)*np.sqrt(ann)
    annr = nav**(ann/m) - 1.0
    sharpe = annr/vol if vol > 1e-12 else 0.0
    bnav = 1.0; bm = 0; bsum = 0.0
    for i in range(i0, n):
        b = bench[i]
        if np.isfinite(b):
            bnav *= (1.0 + b); bsum += b; bm += 1
    bmean = bsum/bm if bm else 0.0
    bvar = 0.0
    for i in range(i0, n):
        b = bench[i]
        if np.isfinite(b): bvar += (b-bmean)**2
    bvar /= max(bm-1, 1)
    bvol = np.sqrt(bvar)*np.sqrt(ann)
    bann = bnav**(ann/bm) - 1.0 if bnav > 0 else 0.0
    bsharpe = bann/bvol if bvol > 1e-12 else 0.0
    for i in range(i0, n):
        if w[i] != 0 and np.isfinite(ret[i]):
            nz += 1
            if ret[i] > 0: wins += 1
    win_d = wins/nz if nz else 0.0
    return annr, vol, sharpe, mdd, bann, bsharpe, win_d, m

@njit(cache=True)
def wf_run_numba(rets, R, years_idx, i_train, n):
    csum = np.zeros((R, n+1))
    csum2 = np.zeros((R, n+1))
    for r in range(R):
        s1 = 0.0; s2 = 0.0
        for i in range(n):
            v = rets[r, i]
            s1 += v; s2 += v*v
            csum[r, i+1] = s1; csum2[r, i+1] = s2
    out = np.full(n, np.nan)
    chosen = np.full(years_idx.shape[0], -1, np.int64)
    for yi in range(years_idx.shape[0]):
        i = years_idx[yi]
        j = years_idx[yi+1] if yi+1 < years_idx.shape[0] else n
        cnt = i - i_train
        if cnt < 200:
            continue
        best = -1e300; bk = 0
        for r in range(R):
            s1 = csum[r, i] - csum[r, i_train]
            s2 = csum2[r, i] - csum2[r, i_train]
            mu = s1 / cnt
            var = s2 / cnt - mu*mu
            if var > 1e-12:
                sh = mu / np.sqrt(max(var, 1e-18))
            else:
                sh = -1e9
            if sh > best:
                best = sh; bk = r
        chosen[yi] = bk
        for i2 in range(i, j):
            out[i2] = rets[bk, i2]
    return out, chosen

@njit(cache=True)
def process_chunk(combos, x, ref, close_arr, mask, cal_idx, r1, r2, bench,
                  years_idx, i_eval, i_train, cost=0.000147):
    """Process one chunk of combos (shape ncomb,5) with prefix caching.
    Returns arrays for each combo: status (0=valid,1=data不支持,2=C数据不支持,3=执行失败),
    nwin, ann, vol, sharpe, mdd, bann, bsharpe, excess, wind, ndays,
    hdays, hsegs, hsegs_nz, hdays_nz, hentries, hha, hhn, hratio, hfreq, nwt, nwlag, chosen_json, okk.
    """
    ncomb = combos.shape[0]
    T = x.shape[0]
    nwins = WINDOWS.shape[0]
    # output arrays
    status = np.zeros(ncomb, np.int8)
    nwin = np.zeros(ncomb, np.int32)
    annr_a = np.zeros(ncomb); vol_a = np.zeros(ncomb); sh_a = np.zeros(ncomb); mdd_a = np.zeros(ncomb)
    bann_a = np.zeros(ncomb); bsh_a = np.zeros(ncomb); exc_a = np.zeros(ncomb); win_a = np.zeros(ncomb); ndays_a = np.zeros(ncomb, np.int64)
    hdays_a = np.zeros(ncomb, np.int64); hsegs_a = np.zeros(ncomb, np.int64); hsegsnz_a = np.zeros(ncomb, np.int64)
    hdaysnz_a = np.zeros(ncomb, np.int64); hent_a = np.zeros(ncomb, np.int64)
    hha_a = np.zeros(ncomb); hhn_a = np.zeros(ncomb); hratio_a = np.zeros(ncomb); hfreq_a = np.zeros(ncomb)
    nwt_a = np.zeros(ncomb); nwlag_a = np.zeros(ncomb, np.int64); chosen_a = np.zeros((ncomb, years_idx.shape[0]), np.int64); okk_a = np.zeros(ncomb, np.int32)
    # scratch arrays
    ze = np.empty((nwins, T))
    rets = np.empty((2*nwins, T))
    wpos = np.empty((nwins, T), np.int8)
    wneg = np.empty((nwins, T), np.int8)
    wfin = np.zeros(T, np.int8)
    rank_buf = np.empty(T, np.int64)
    tree_buf = np.empty(T + 1, np.int64)
    pct_buf = np.empty(T)
    zf_buf = np.empty(T)
    w_buf = np.empty(T, np.int8)
    a_buf = np.empty(T)
    c_buf = np.empty(T)
    idx = 0
    while idx < ncomb:
        b = combos[idx, 0]; c = combos[idx, 1]; d = combos[idx, 2]; e = combos[idx, 3]
        # group end with same b,c,d,e
        j = idx + 1
        while j < ncomb and combos[j,0] == b and combos[j,1] == c and combos[j,2] == d and combos[j,3] == e:
            j += 1
        if c >= 9:
            for q in range(idx, j):
                status[q] = 2
            idx = j
            continue
        # compute prefix ze[k] once for this group
        for ki in range(nwins):
            k = WINDOWS[ki]
            z = NB.apply_B(b, x, k, cal_idx)
            z = NB.apply_C(c, z, k, cal_idx)
            z = NB.apply_D(d, z, k)
            z = NB.apply_E(e, z, k)
            for ii in range(T):
                ze[ki, ii] = z[ii]
        for q in range(idx, j):
            f = combos[q, 4]
            uses = B_USES[b] or C_USES[c] or D_USES[d] or E_USES[e] or F_USES[f]
            kend = nwins if uses else 1
            # init rets active rows NaN; wpos/wneg zero
            Ractive = 2 * kend
            for r in range(Ractive):
                for ii in range(T):
                    rets[r, ii] = np.nan
            ok = 0
            for ki in range(kend):
                k = WINDOWS[ki]
                zf = NB.apply_F(f, ze[ki], k, ref, mask)
                for ii in range(T):
                    zf_buf[ii] = zf[ii]
                cntfin = 0
                for ii in range(T):
                    if np.isfinite(zf_buf[ii]):
                        cntfin += 1
                        if cntfin >= 300:
                            break
                if cntfin < 300:
                    continue
                roll_rank_into(zf_buf, 252, rank_buf, tree_buf, pct_buf)
                state_pos_into(pct_buf, w_buf)
                pnl_into(w_buf, r1, r2, cost, a_buf, c_buf)
                for ii in range(T):
                    rets[2*ki, ii] = a_buf[ii] - c_buf[ii]
                    rets[2*ki+1, ii] = -a_buf[ii] - c_buf[ii]
                    wpos[ki, ii] = w_buf[ii]
                    wneg[ki, ii] = -w_buf[ii]
                ok += 1
            if ok == 0:
                status[q] = 1
                idx += 1
                continue
            wf, chosen = wf_run_numba(rets, Ractive, years_idx, i_train, T)
            for ii in range(T):
                wfin[ii] = 0
            for yi in range(years_idx.shape[0]):
                i0 = years_idx[yi]
                i1 = years_idx[yi+1] if yi+1 < years_idx.shape[0] else T
                bk = chosen[yi]
                if bk < 0:
                    continue
                ki = bk // 2
                if ki >= kend:
                    continue
                if bk % 2 == 0:
                    for ii in range(i0, i1): wfin[ii] = wpos[ki, ii]
                else:
                    for ii in range(i0, i1): wfin[ii] = wneg[ki, ii]
            m = metrics_kernel(wf, wfin, bench, i_eval)
            hd, hsg, hsn, hdn, he, hha, hhn = holding(wfin, i_eval)
            lag = int(max(5, round(2*hha))) if hha else 5
            tv = nw_t(wf[i_eval:], lag)
            status[q] = 0
            nwin[q] = ok
            annr_a[q] = m[0]; vol_a[q] = m[1]; sh_a[q] = m[2]; mdd_a[q] = m[3]
            bann_a[q] = m[4]; bsh_a[q] = m[5]; exc_a[q] = m[0] - m[4]; win_a[q] = m[6]; ndays_a[q] = int(m[7])
            hdays_a[q] = hd; hsegs_a[q] = hsg; hsegsnz_a[q] = hsn; hdaysnz_a[q] = hdn; hent_a[q] = he
            hha_a[q] = hha; hhn_a[q] = hhn
            hratio_a[q] = (hdn / hd) if hd else 0.0
            hfreq_a[q] = (he / (hd / 252.0)) if hd else 0.0
            nwt_a[q] = tv; nwlag_a[q] = lag; okk_a[q] = ok
            for yi in range(years_idx.shape[0]):
                chosen_a[q, yi] = chosen[yi]
            idx += 1
        idx = j
    return (status, nwin, annr_a, vol_a, sh_a, mdd_a, bann_a, bsh_a, exc_a, win_a, ndays_a,
            hdays_a, hsegs_a, hsegsnz_a, hdaysnz_a, hent_a, hha_a, hhn_a, hratio_a, hfreq_a,
            nwt_a, nwlag_a, chosen_a, okk_a)
