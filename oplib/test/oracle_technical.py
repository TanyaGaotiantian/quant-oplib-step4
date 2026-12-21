#!/usr/bin/env python3
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from oracle_core import make_data, to_payload, run_node, arr, rolling, ema_leading, wilder_seed, tr_ref

def ref_ema_leading(x, w):
    return ema_leading(x, w)

def build():
    D = make_data(T=320, seed=7)
    o, h, l, c, v, oi = D['open'], D['high'], D['low'], D['close'], D['volume'], D['oi']
    T = len(c)
    cases = []
    # true range / atr
    tr = tr_ref(h, l, c)
    cases.append(('true_range(high, low, close)', tr))
    for w in [5, 14]:
        atr = wilder_seed(tr, w)
        cases.append((f'atr(high, low, close, {w})', atr))
        atr_sma = rolling(tr, w, lambda a: a.mean())
        cases.append((f'atr_sma(high, low, close, {w})', atr_sma))
    # rsi wilder
    def rsi_ref(x, w):
        out = np.full(len(x), np.nan)
        gains = np.full(len(x), np.nan); losses = np.full(len(x), np.nan)
        for i in range(1, len(x)):
            d = x[i] - x[i-1]
            gains[i] = max(d, 0); losses[i] = max(-d, 0)
        if len(x) <= w: return out
        if np.isnan(gains[1:w+1]).any(): return out
        ag = gains[1:w+1].mean(); al = losses[1:w+1].mean()
        out[w] = 100 * ag / (ag + al) if ag + al > 0 else 50
        for i in range(w + 1, len(x)):
            d = x[i] - x[i-1]
            g = max(d, 0); l_ = max(-d, 0)
            ag = (ag * (w - 1) + g) / w; al = (al * (w - 1) + l_) / w
            out[i] = 100 * ag / (ag + al) if ag + al > 0 else 50
        return out
    def rsi_sma_ref(x, w):
        out = np.full(len(x), np.nan)
        for i in range(w, len(x)):
            g = 0.0; l_ = 0.0
            for k in range(i - w + 1, i + 1):
                d = x[k] - x[k-1]
                if d > 0: g += d
                else: l_ -= d
            out[i] = 100 * g / (g + l_) if g + l_ > 0 else 50
        return out
    def cmo_ref(x, w):
        out = np.full(len(x), np.nan)
        for i in range(w, len(x)):
            g = 0.0; l_ = 0.0
            for k in range(i - w + 1, i + 1):
                d = x[k] - x[k-1]
                if d > 0: g += d
                else: l_ -= d
            out[i] = 100 * (g - l_) / (g + l_) if g + l_ > 0 else 0
        return out
    for w in [5, 14]:
        cases.append((f'rsi(close, {w})', rsi_ref(c, w)))
        cases.append((f'rsi_sma(close, {w})', rsi_sma_ref(c, w)))
        cases.append((f'cmo(close, {w})', cmo_ref(c, w)))
    # stoch
    def stoch_k_ref(h, l, c, w):
        out = np.full(len(c), np.nan)
        for i in range(w - 1, len(c)):
            hi = h[i-w+1:i+1].max(); lo = l[i-w+1:i+1].min()
            out[i] = 50 if hi == lo else 100 * (c[i] - lo) / (hi - lo)
        return out
    for w in [5, 14]:
        sk = stoch_k_ref(h, l, c, w)
        cases.append((f'stoch_k(high, low, close, {w})', sk))
        cases.append((f'stoch_d(high, low, close, {w}, 3)', rolling(sk, 3, lambda a: a.mean())))
        # williams
        wr = np.full(T, np.nan)
        for i in range(w - 1, T):
            hi = h[i-w+1:i+1].max(); lo = l[i-w+1:i+1].min()
            wr[i] = -50 if hi == lo else -100 * (hi - c[i]) / (hi - lo)
        cases.append((f'williams_r(high, low, close, {w})', wr))
        # cci
        tp = (h + l + c) / 3
        cci = np.full(T, np.nan)
        for i in range(w - 1, T):
            m = tp[i-w+1:i+1].mean(); mad = np.mean(np.abs(tp[i-w+1:i+1] - m))
            cci[i] = 0 if mad == 0 else (tp[i] - m) / (0.015 * mad)
        cases.append((f'cci(high, low, close, {w})', cci))
    # volatility
    def hist_vol_ref(c, w, ann=252):
        r = np.full(len(c), np.nan)
        for i in range(1, len(c)):
            r[i] = np.log(c[i] / c[i-1])
        out = np.full(len(c), np.nan)
        for i in range(w, len(c)):
            if np.isnan(r[i-w+1:i+1]).any(): continue
            out[i] = np.sqrt(np.var(r[i-w+1:i+1], ddof=1) * ann)
        return out
    for w in [10, 20]:
        cases.append((f'hist_vol(close, {w}, 252)', hist_vol_ref(c, w, 252)))
        cases.append((f'hist_vol(close, {w})', hist_vol_ref(c, w, 252)))
        pk = np.full(T, np.nan)
        for i in range(w - 1, T):
            hl = np.log(h[i-w+1:i+1] / l[i-w+1:i+1])
            pk[i] = np.sqrt(np.mean(hl ** 2) / (4 * np.log(2)) * 252)
        cases.append((f'parkinson_vol(high, low, {w}, 252)', pk))
        cases.append((f'parkinson_vol(high, low, {w})', pk))
        gk = np.full(T, np.nan)
        for i in range(w - 1, T):
            hl = np.log(h[i-w+1:i+1] / l[i-w+1:i+1]); co = np.log(c[i-w+1:i+1] / o[i-w+1:i+1])
            gk[i] = np.sqrt(np.mean(0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2) * 252)
        cases.append((f'garman_klass_vol(open, high, low, close, {w}, 252)', gk))
        cases.append((f'garman_klass_vol(open, high, low, close, {w})', gk))
        # bollinger
        mid = rolling(c, w, lambda a: a.mean()); sd = rolling(c, w, lambda a: a.std(ddof=1))
        cases.append((f'boll_mid(close, {w})', mid))
        cases.append((f'boll_std(close, {w})', sd))
        cases.append((f'boll_upper(close, {w}, 2)', mid + 2 * sd))
        cases.append((f'boll_lower(close, {w}, 2)', mid - 2 * sd))
        cases.append((f'boll_bandwidth(close, {w}, 2)', 4 * sd / np.abs(mid)))
        cases.append((f'boll_percent_b(close, {w}, 2)', (c - (mid - 2 * sd)) / (4 * sd)))
        # keltner
        em = ema_leading(c, w)
        cases.append((f'keltner_mid(high, low, close, {w}, 10)', em))
        cases.append((f'keltner_upper(high, low, close, {w}, 10, 2)', em + 2 * wilder_seed(tr_ref(h, l, c), 10)))
        cases.append((f'keltner_lower(high, low, close, {w}, 10, 2)', em - 2 * wilder_seed(tr_ref(h, l, c), 10)))
        atrv = wilder_seed(tr_ref(h, l, c), w)
        sq = np.full(T, np.nan)
        for i in range(w - 1, T):
            if np.isnan(sd[i]) or np.isnan(atrv[i]): continue
            bbw = 4 * sd[i] / abs(mid[i]); kw = 4 * atrv[i] / abs(mid[i])
            sq[i] = 1.0 if bbw < kw else 0.0
        cases.append((f'vol_squeeze(high, low, close, {w}, 2)', sq))
    # volume / flow
    def obv_ref(c, v):
        out = np.full(len(c), np.nan); acc = v[0]; out[0] = acc
        for i in range(1, len(c)):
            if c[i] > c[i-1]: acc += v[i]
            elif c[i] < c[i-1]: acc -= v[i]
            out[i] = acc
        return out
    cases.append(('obv(close, volume)', obv_ref(c, v)))
    def ad_ref(h, l, c, v):
        out = np.full(len(c), np.nan); acc = 0.0
        for i in range(len(c)):
            rng = h[i] - l[i]
            mfv = 0.0 if rng == 0 else ((c[i] - l[i]) - (h[i] - c[i])) / rng * v[i]
            acc += mfv; out[i] = acc
        return out
    cases.append(('ad_line(high, low, close, volume)', ad_ref(h, l, c, v)))
    for w in [10, 20]:
        cmf = np.full(T, np.nan); mfi = np.full(T, np.nan); vwap = np.full(T, np.nan)
        tp = (h + l + c) / 3
        for i in range(w - 1, T):
            sl = slice(i - w + 1, i + 1)
            rng = h[sl] - l[sl]
            mfv = np.where(rng == 0, 0.0, ((c[sl] - l[sl]) - (h[sl] - c[sl])) / np.where(rng == 0, 1, rng) * v[sl])
            cmf[i] = mfv.sum() / v[sl].sum()
            vwap[i] = (tp[sl] * v[sl]).sum() / v[sl].sum()
        for i in range(w, T):
            pos = 0.0; neg = 0.0
            for k in range(i - w + 1, i + 1):
                rmf = tp[k] * v[k]
                if tp[k] > tp[k-1]: pos += rmf
                elif tp[k] < tp[k-1]: neg += rmf
            mfi[i] = 50 if pos + neg == 0 else 100 * pos / (pos + neg)
        cases.append((f'cmf(high, low, close, volume, {w})', cmf))
        cases.append((f'mfi(high, low, close, volume, {w})', mfi))
        cases.append((f'vwap_rolling(high, low, close, volume, {w})', vwap))
        cases.append((f'price_volume_corr(close, volume, {w})', rolling2(c, v, w)))
        cases.append((f'price_oi_corr(close, oi, {w})', rolling2(c, oi, w)))
    cases.append(('volume_oscillator(volume, 5, 20)', 100 * (rolling(v, 5, lambda a: a.mean()) - rolling(v, 20, lambda a: a.mean())) / rolling(v, 20, lambda a: a.mean())))
    for lag in [1, 5]:
        oc = np.full(T, np.nan); op = np.full(T, np.nan)
        oc[lag:] = oi[lag:] - oi[:-lag]
        op[lag:] = oi[lag:] / oi[:-lag] - 1
        cases.append((f'oi_change(oi, {lag})', oc))
        cases.append((f'oi_pct_change(oi, {lag})', op))
    # macd / trend
    for fast, slow, sig in [(10, 20, 5), (5, 30, 10)]:
        ef = ema_leading(c, fast); es = ema_leading(c, slow)
        line = ef - es
        signal = ema_leading(line, sig)
        cases.append((f'macd_line(close, {fast}, {slow})', line))
        cases.append((f'macd_signal(close, {fast}, {slow}, {sig})', signal))
        cases.append((f'macd_hist(close, {fast}, {slow}, {sig})', line - signal))
        # cross
        ma_f = rolling(c, fast, lambda a: a.mean()); ma_s = rolling(c, slow, lambda a: a.mean())
        cu = np.full(T, np.nan); cd = np.full(T, np.nan)
        for i in range(1, T):
            if np.isfinite(ma_f[i]) and np.isfinite(ma_s[i]) and np.isfinite(ma_f[i-1]) and np.isfinite(ma_s[i-1]):
                cu[i] = 1.0 if (ma_f[i] > ma_s[i] and ma_f[i-1] <= ma_s[i-1]) else 0.0
                cd[i] = 1.0 if (ma_f[i] < ma_s[i] and ma_f[i-1] >= ma_s[i-1]) else 0.0
        cases.append((f'ma_cross_up(close, {fast}, {slow})', cu))
        cases.append((f'ma_cross_down(close, {fast}, {slow})', cd))
    for w1, w2, w3 in [(5, 20, 60)]:
        a = rolling(c, w1, lambda a: a.mean()); b = rolling(c, w2, lambda a: a.mean()); cc = rolling(c, w3, lambda a: a.mean())
        vals = np.where((a > b) & (b > cc), 1.0, 0.0); vals[~(np.isfinite(a) & np.isfinite(b) & np.isfinite(cc))] = np.nan; cases.append((f'ma_bull_stack(close, {w1}, {w2}, {w3})', vals))
    for w in [10, 20]:
        e1 = ema_leading(c, w); e2 = ema_leading(e1, w); e3 = ema_leading(e2, w)
        trix = np.full(T, np.nan)
        for i in range(1, T):
            if np.isfinite(e3[i]) and np.isfinite(e3[i-1]) and e3[i-1] != 0:
                trix[i] = 100 * (e3[i] / e3[i-1] - 1)
        cases.append((f'trix(close, {w})', trix))
    for lw, sw in [(10, 5), (20, 5)]:
        pc = np.full(T, np.nan); apc = np.full(T, np.nan)
        pc[1:] = c[1:] / c[:-1] - 1; apc[1:] = np.abs(pc[1:])
        e1 = ema_leading(pc, lw); e2 = ema_leading(e1, sw)
        a1 = ema_leading(apc, lw); a2 = ema_leading(a1, sw)
        tsi = np.full(T, np.nan)
        for i in range(T):
            if np.isfinite(e2[i]) and np.isfinite(a2[i]):
                tsi[i] = 0.0 if a2[i] == 0 else 100 * e2[i] / a2[i]
        cases.append((f'tsi(close, {lw}, {sw})', tsi))
    for w in [10, 20]:
        mom = pd.Series(c).pct_change(w).values
        cases.append((f'momentum(close, {w})', mom))
        acc = np.full(T, np.nan)
        for i in range(2 * w, T):
            acc[i] = (c[i] / c[i-w] - 1) - (c[i-w] / c[i-2*w] - 1)
        cases.append((f'mom_accel(close, {w})', acc))
        dh = rolling(h, w, lambda a: a.max()); dl = rolling(l, w, lambda a: a.min())
        cases.append((f'donchian_high(high, {w})', dh))
        cases.append((f'donchian_low(low, {w})', dl))
        cases.append((f'donchian_mid(high, low, {w})', (dh + dl) / 2))
        cases.append((f'donchian_position(high, low, close, {w})', rolling3(h, l, c, w)))
        # breakout
        bu = np.full(T, np.nan); bd = np.full(T, np.nan)
        for i in range(w, T):
            bu[i] = 1.0 if c[i] > c[i-w:i].max() else 0.0
            bd[i] = 1.0 if c[i] < c[i-w:i].min() else 0.0
        cases.append((f'breakout_up(close, {w})', bu))
        cases.append((f'breakout_down(close, {w})', bd))
        # false breakout
        fbu = np.full(T, np.nan); fbd = np.full(T, np.nan)
        for i in range(w, T):
            flag = 0
            for s in range(max(w, i - 3 + 1), i):
                if bu[s] == 1.0 and c[i] < c[s-w:s].max(): flag = 1; break
            fbu[i] = flag
            flag = 0
            for s in range(max(w, i - 3 + 1), i):
                if bd[s] == 1.0 and c[i] > c[s-w:s].min(): flag = 1; break
            fbd[i] = flag
        cases.append((f'false_breakout_up(close, {w}, 3)', fbu))
        cases.append((f'false_breakout_down(close, {w}, 3)', fbd))
        # divergence price vs momentum
        mom = pd.Series(c).pct_change(w).values
        bear = np.full(T, np.nan); bull = np.full(T, np.nan)
        for i in range(2 * w - 1, T):
            pm1 = c[i-2*w+1:i-w+1].max(); pm2 = c[i-w+1:i+1].max()
            im1 = mom[i-2*w+1:i-w+1].max(); im2 = mom[i-w+1:i+1].max()
            if np.isnan(mom[i-2*w+1:i+1]).any(): pass
            else:
                bear[i] = 1.0 if (pm2 > pm1 and im2 < im1) else 0.0
                pmn1 = c[i-2*w+1:i-w+1].min(); pmn2 = c[i-w+1:i+1].min()
                imn1 = mom[i-2*w+1:i-w+1].min(); imn2 = mom[i-w+1:i+1].min()
                bull[i] = 1.0 if (pmn2 < pmn1 and imn2 > imn1) else 0.0
        cases.append((f'bearish_divergence(close, momentum(close, {w}), {w})', bear))
        cases.append((f'bullish_divergence(close, momentum(close, {w}), {w})', bull))
    # adx / di
    def di_adx_ref(h, l, c, w):
        T = len(c); tr = tr_ref(h, l, c)
        pdm = np.full(T, np.nan); mdm = np.full(T, np.nan)
        for i in range(1, T):
            up = h[i] - h[i-1]; dn = l[i-1] - l[i]
            pdm[i] = up if (up > dn and up > 0) else 0.0
            mdm[i] = dn if (dn > up and dn > 0) else 0.0
        smTr = wilder_seed(tr, w); smP = wilder_seed(pdm, w); smM = wilder_seed(mdm, w)
        pdi = np.full(T, np.nan); mdi = np.full(T, np.nan); dx = np.full(T, np.nan)
        for i in range(T):
            if np.isfinite(smTr[i]) and smTr[i] != 0 and np.isfinite(smP[i]) and np.isfinite(smM[i]):
                pdi[i] = 100 * smP[i] / smTr[i]; mdi[i] = 100 * smM[i] / smTr[i]
                dx[i] = 0 if pdi[i] + mdi[i] == 0 else 100 * abs(pdi[i] - mdi[i]) / (pdi[i] + mdi[i])
        return pdi, mdi, wilder_seed(dx, w)
    for w in [14]:
        pdi, mdi, adx = di_adx_ref(h, l, c, w)
        cases.append((f'plus_di(high, low, close, {w})', pdi))
        cases.append((f'minus_di(high, low, close, {w})', mdi))
        cases.append((f'adx(high, low, close, {w})', adx))
        au = np.full(T, np.nan); ad = np.full(T, np.nan)
        for i in range(w - 1, T):
            hi = h[i-w+1:i+1]; lo = l[i-w+1:i+1]
            au[i] = 100 * (np.argmax(hi)) / (w - 1)
            ad[i] = 100 * (np.argmin(lo)) / (w - 1)
        cases.append((f'aroon_up(high, {w})', au))
        cases.append((f'aroon_down(low, {w})', ad))
    return D, cases

def rolling2(a, b, w):
    a = np.asarray(a, float); b = np.asarray(b, float)
    out = np.full(len(a), np.nan)
    for i in range(w - 1, len(a)):
        wa = a[i-w+1:i+1]; wb = b[i-w+1:i+1]
        if wa.std() > 0 and wb.std() > 0:
            out[i] = np.corrcoef(wa, wb)[0, 1]
    return out

def rolling3(h, l, c, w):
    out = np.full(len(c), np.nan)
    for i in range(w - 1, len(c)):
        hi = h[i-w+1:i+1].max(); lo = l[i-w+1:i+1].min()
        out[i] = 0.5 if hi == lo else (c[i] - lo) / (hi - lo)
    return out

if __name__ == '__main__':
    D, cases = build()
    payload = to_payload(D, [f for f, _ in cases])
    results = run_node(payload)
    failed = 0; maxerr = 0.0
    for (formula, ref), res in zip(cases, results):
        if not res.get('ok'):
            print('FAIL(parse/eval):', formula, res.get('error')); failed += 1; continue
        got = arr(res['values']); ref = np.asarray(ref, float)
        if got.shape != ref.shape:
            print('FAIL(shape):', formula, got.shape, ref.shape); failed += 1; continue
        nan_ref = np.isnan(ref); nan_got = np.isnan(got)
        if not np.array_equal(nan_ref, nan_got):
            d = np.where(nan_ref != nan_got)[0]
            print('FAIL(nan):', formula, 'n', len(d), 'first', d[:5], 'got', got[d[:3]], 'ref', ref[d[:3]])
            failed += 1; continue
        mask = ~nan_ref
        if mask.any():
            err = np.max(np.abs(got[mask] - ref[mask]) / np.maximum(1.0, np.abs(ref[mask])))
            maxerr = max(maxerr, err)
            if err > 1e-8:
                idx = np.where(mask)[0][np.argmax(np.abs(got[mask] - ref[mask]) / np.maximum(1.0, np.abs(ref[mask])))]
                print('FAIL(value):', formula, 'maxerr', err, 'at', idx, 'got', got[idx], 'ref', ref[idx])
                failed += 1; continue
    print(f'technical cases={len(cases)} failed={failed} max_rel_err={maxerr:.3e}')
    sys.exit(1 if failed else 0)
