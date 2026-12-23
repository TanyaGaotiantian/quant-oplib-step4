import { OplibError } from '../errors.mjs';
import { numOut, assertWindow } from '../util.mjs';
import { meanOf, stdOf, quantileOf, logRatio, corrOf, CompensatedSum, simpleReturn, weightedMean, neumaierSum, centeredSamples, signedChangeShare } from '../stats.mjs';
import { applyTS1, applyTS2, vecOrMat, seriesShape, emaVec, smoothVec } from './timeseries.mjs';

// Generic N-input series map preserving scalar/vector/matrix shape.
function mapN(inputs, ctx, fn) {
  const parsed = inputs.map(v => vecOrMat(v, ctx));
  const T = parsed[0].T;
  for (const p of parsed) if (p.T !== T) throw new OplibError('E_SHAPE_MISMATCH', 'time length mismatch');
  const mat = parsed.some(p => p.mat);
  if (!mat) return fn(parsed.map(p => p.data[0]));
  const N = parsed.find(p => p.mat).N;
  const cols = parsed.map(p => Array.from({ length: N }, (_, j) => Array.from({ length: T }, (_, i) => p.mat ? p.data[i][j] : p.data[0][i])));
  const outs = [];
  for (let j = 0; j < N; j++) outs.push(fn(cols.map(c => c[j])));
  const out = new Array(T);
  for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = outs[j][i]; out[i] = row; }
  return out;
}
function smaArr(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) out[i] = meanOf(x, i - w + 1, i);
  return out;
}
function trArr(h, l, c) {
  const T = c.length, tr = new Array(T).fill(NaN);
  for (let i = 0; i < T; i++) {
    if (!Number.isFinite(h[i]) || !Number.isFinite(l[i])) continue;
    if (i === 0) { tr[i] = numOut(h[i] - l[i]); continue; }
    if (!Number.isFinite(c[i - 1])) continue;
    tr[i] = numOut(Math.max(h[i] - l[i], Math.abs(h[i] - c[i - 1]), Math.abs(l[i] - c[i - 1])));
  }
  return tr;
}
function wilderFromArr(x, w) {
  return smoothVec(x, w, 1 / w);
}
function rollingApply(x, w, fn) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) {
    const arr = x.slice(i - w + 1, i + 1);
    if (arr.some(v => !Number.isFinite(v))) continue;
    out[i] = numOut(fn(arr));
  }
  return out;
}

function rollingChangeShare(x,w,mode) {
  const gains = new Array(x.length).fill(NaN), losses = new Array(x.length).fill(NaN);
  for (let i=1; i<x.length; i++) {
    const change = x[i]-x[i-1];
    if (!Number.isFinite(change)) continue;
    gains[i] = Math.max(0,change);
    losses[i] = Math.max(0,-change);
  }
  const g = smaArr(gains,w), l = smaArr(losses,w);
  return g.map((value,i)=>signedChangeShare(value,l[i],mode));
}

export const technicalOps = {
  true_range: { fn: (h, l, c, ctx) => mapN([h, l, c], ctx, ([hh, ll, cc]) => trArr(hh, ll, cc)) },
  atr: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const tr = trArr(hh, ll, cc);
      return wilderFromArr(tr, w);
    });
  } },
  atr_sma: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => rollingApply(trArr(hh, ll, cc), w, a => meanOf(a)));
  } },
  rsi: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(x, ctx, v => {
      const T = v.length;
      const gains = new Array(T).fill(NaN), losses = new Array(T).fill(NaN);
      for (let i = 1; i < T; i++) {
        if (!Number.isFinite(v[i]) || !Number.isFinite(v[i - 1])) continue;
        const d = v[i] - v[i - 1];
        if (!Number.isFinite(d)) continue;
        gains[i] = d > 0 ? d : 0; losses[i] = d < 0 ? -d : 0;
      }
      const ag = wilderFromArr(gains, w), al = wilderFromArr(losses, w);
      return ag.map((g,i)=>signedChangeShare(g,al[i],'rsi'));
    });
  } },
  rsi_sma: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(x,ctx,v=>rollingChangeShare(v,w,'rsi'));
  } },
  cmo: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(x,ctx,v=>rollingChangeShare(v,w,'cmo'));
  } },
  stoch_k: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let hi = -Infinity, lo = Infinity, ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (!Number.isFinite(hh[k]) || !Number.isFinite(ll[k]) || !Number.isFinite(cc[k])) { ok = false; break; }
          hi = Math.max(hi, hh[k]); lo = Math.min(lo, ll[k]);
        }
        if (!ok) continue;
        out[i] = hi === lo ? 50 : numOut(100 * (cc[i] - lo) / (hi - lo));
      }
      return out;
    });
  } },
  stoch_d: { fn: (h, l, c, w, smooth, ctx) => {
    assertWindow(w, 'w', 1); assertWindow(smooth, 'smooth', 1);
    const k = technicalOps.stoch_k.fn(h, l, c, w, ctx);
    return mapN([k], ctx, ([kk]) => smaArr(kk, smooth));
  } },
  williams_r: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let hi = -Infinity, lo = Infinity, ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (!Number.isFinite(hh[k]) || !Number.isFinite(ll[k]) || !Number.isFinite(cc[k])) { ok = false; break; }
          hi = Math.max(hi, hh[k]); lo = Math.min(lo, ll[k]);
        }
        if (ok) out[i] = hi === lo ? -50 : numOut(-100 * (hi - cc[i]) / (hi - lo));
      }
      return out;
    });
  } },
  cci: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, tp = new Array(T).fill(NaN);
      for (let i = 0; i < T; i++) tp[i] = meanOf([hh[i],ll[i],cc[i]]);
      const out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const samples = centeredSamples(tp,i-w+1,i);
        if (!samples) continue;
        const mad = meanOf(samples.values.map(Math.abs));
        out[i] = mad === 0 ? 0 : numOut((samples.values.at(-1)/mad)/0.015);
      }
      return out;
    });
  } },
  hist_vol: { fn: (c, w, ann, ctx) => {
    assertWindow(w, 'w', 2);
    const A = typeof ann === 'number' ? ann : 252;
    if (!(A > 0)) throw new OplibError('E_BAD_ARG', 'ann>0');
    return applyTS1(c, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      const r = new Array(T).fill(NaN);
      for (let i = 1; i < T; i++) if (Number.isFinite(v[i]) && Number.isFinite(v[i - 1]) && v[i - 1] > 0 && v[i] > 0) r[i] = logRatio(v[i],v[i-1]);
      for (let i = w; i < T; i++) { out[i] = numOut(stdOf(r,i-w+1,i)*Math.sqrt(A)); }
      return out;
    });
  } },
  parkinson_vol: { fn: (h, l, w, ann, ctx) => {
    assertWindow(w, 'w', 1);
    const A = typeof ann === 'number' ? ann : 252;
    return mapN([h, l], ctx, ([hh, ll]) => {
      const T = hh.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = new CompensatedSum(); let ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(hh[k]) || !Number.isFinite(ll[k]) || hh[k] <= 0 || ll[k] <= 0) { ok = false; break; } const q = logRatio(hh[k],ll[k]); s.add(q*q); }
        if (ok) out[i] = numOut(Math.sqrt((s.value()/w)/(4*Math.LN2))*Math.sqrt(A));
      }
      return out;
    });
  } },
  garman_klass_vol: { fn: (o, h, l, c, w, ann, ctx) => {
    assertWindow(w, 'w', 1);
    const A = typeof ann === 'number' ? ann : 252;
    return mapN([o, h, l, c], ctx, ([oo, hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = new CompensatedSum(); let ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (![oo[k], hh[k], ll[k], cc[k]].every(Number.isFinite) || oo[k] <= 0 || hh[k] <= 0 || ll[k] <= 0 || cc[k] <= 0) { ok = false; break; }
          const hl = logRatio(hh[k],ll[k]), co = logRatio(cc[k],oo[k]);
          s.add(0.5 * hl * hl - (2 * Math.LN2 - 1) * co * co);
        }
        if (ok) out[i] = numOut(Math.sqrt(Math.max(0,s.value()/w))*Math.sqrt(A));
      }
      return out;
    });
  } },
  boll_mid: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => smaArr(v, w)); } },
  boll_std: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { const va = stdOf(v, i - w + 1, i, 1); if (va >= 0) o[i] = numOut(va); } return o; }); } },
  boll_upper: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 2); const K = typeof k === 'number' ? k : 2; if (!(K >= 0)) throw new OplibError('E_BAD_ARG', 'k>=0');
    return applyTS1(x, ctx, v => {
      const T = v.length, m = smaArr(v, w), o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) { const va = stdOf(v, i - w + 1, i, 1); if (Number.isFinite(m[i]) && va >= 0) o[i] = numOut(m[i] + K * va); }
      return o;
    });
  } },
  boll_lower: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 2); const K = typeof k === 'number' ? k : 2; if (!(K >= 0)) throw new OplibError('E_BAD_ARG', 'k>=0');
    return applyTS1(x, ctx, v => {
      const T = v.length, m = smaArr(v, w), o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) { const va = stdOf(v, i - w + 1, i, 1); if (Number.isFinite(m[i]) && va >= 0) o[i] = numOut(m[i] - K * va); }
      return o;
    });
  } },
  boll_bandwidth: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 2); const K = typeof k === 'number' ? k : 2;
    return applyTS1(x, ctx, v => {
      const T = v.length, m = smaArr(v, w), o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) { const va = stdOf(v, i - w + 1, i, 1); if (Number.isFinite(m[i]) && m[i] !== 0 && va >= 0) o[i] = numOut(2 * K * va / Math.abs(m[i])); }
      return o;
    });
  } },
  boll_percent_b: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 2); const K = typeof k === 'number' ? k : 2;
    return applyTS1(x, ctx, v => {
      const T = v.length, m = smaArr(v, w), o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) { const va = stdOf(v, i - w + 1, i, 1); if (!Number.isFinite(v[i]) || !Number.isFinite(m[i]) || !(va >= 0)) continue; const sd = va; const up = m[i] + K * sd, lo = m[i] - K * sd; o[i] = up === lo ? 0.5 : numOut((v[i] - lo) / (up - lo)); }
      return o;
    });
  } },
  keltner_mid: { fn: (h, l, c, ema_w, atr_w, ctx) => { assertWindow(ema_w, 'ema_w', 1); assertWindow(atr_w, 'atr_w', 1); return mapN([c], ctx, ([cc]) => emaVec(cc, ema_w)); } },
  keltner_upper: { fn: (h, l, c, ema_w, atr_w, mult, ctx) => {
    assertWindow(ema_w, 'ema_w', 1); assertWindow(atr_w, 'atr_w', 1); const M = typeof mult === 'number' ? mult : 2;
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => { const m = emaVec(cc, ema_w), a = wilderFromArr(trArr(hh, ll, cc), atr_w); return cc.map((_, i) => (Number.isFinite(m[i]) && Number.isFinite(a[i]) ? numOut(m[i] + M * a[i]) : NaN)); });
  } },
  keltner_lower: { fn: (h, l, c, ema_w, atr_w, mult, ctx) => {
    assertWindow(ema_w, 'ema_w', 1); assertWindow(atr_w, 'atr_w', 1); const M = typeof mult === 'number' ? mult : 2;
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => { const m = emaVec(cc, ema_w), a = wilderFromArr(trArr(hh, ll, cc), atr_w); return cc.map((_, i) => (Number.isFinite(m[i]) && Number.isFinite(a[i]) ? numOut(m[i] - M * a[i]) : NaN)); });
  } },
  vol_squeeze: { fn: (h, l, c, w, mult, ctx) => {
    assertWindow(w, 'w', 2); const M = typeof mult === 'number' ? mult : 2;
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      const mid = smaArr(cc, w), atr = wilderFromArr(trArr(hh, ll, cc), w);
      for (let i = w - 1; i < T; i++) {
        const va = stdOf(cc, i - w + 1, i, 1);
        if (Number.isFinite(mid[i]) && va >= 0 && Number.isFinite(atr[i]) && mid[i] !== 0 && atr[i] !== 0) {
          const bbw = 2 * M * va / Math.abs(mid[i]);
          const kw = 2 * M * atr[i] / Math.abs(mid[i]);
          out[i] = bbw < kw ? 1 : 0;
        }
      }
      return out;
    });
  } },
  obv: { fn: (c, v, ctx) => mapN([c, v], ctx, ([cc, vv]) => {
    const T = cc.length, out = new Array(T).fill(NaN);
    if (T === 0) return out;
    if (!Number.isFinite(cc[0]) || !Number.isFinite(vv[0])) return out;
    const acc = new CompensatedSum(); acc.add(vv[0]); out[0] = vv[0];
    for (let i = 1; i < T; i++) {
      if (!Number.isFinite(cc[i]) || !Number.isFinite(vv[i]) || !Number.isFinite(cc[i - 1])) break;
      if (cc[i] > cc[i - 1]) acc.add(vv[i]); else if (cc[i] < cc[i - 1]) acc.add(-vv[i]);
      out[i] = numOut(acc.value());
    }
    return out;
  }) },
  ad_line: { fn: (h, l, c, v, ctx) => mapN([h, l, c, v], ctx, ([hh, ll, cc, vv]) => {
    const T = cc.length, out = new Array(T).fill(NaN);
    const acc = new CompensatedSum();
    for (let i = 0; i < T; i++) {
      if (![hh[i], ll[i], cc[i], vv[i]].every(Number.isFinite)) break;
      const range = hh[i] - ll[i];
      const mfv = range === 0 ? 0 : ((cc[i] - ll[i]) - (hh[i] - cc[i])) / range * vv[i];
      acc.add(mfv); out[i] = numOut(acc.value());
    }
    return out;
  }) },
  cmf: { fn: (h, l, c, v, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c, v], ctx, ([hh, ll, cc, vv]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const price = [], weights = []; let ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (![hh[k], ll[k], cc[k], vv[k]].every(Number.isFinite)) { ok = false; break; }
          const range = hh[k] - ll[k];
          price.push(range === 0 ? 0 : ((cc[k]-ll[k])-(hh[k]-cc[k]))/range);
          weights.push(vv[k]);
        }
        if (ok) out[i] = numOut(weightedMean(price,weights));
      }
      return out;
    });
  } },
  mfi: { fn: (h, l, c, v, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c, v], ctx, ([hh, ll, cc, vv]) => {
      const T = cc.length, tp = new Array(T).fill(NaN);
      for (let i = 0; i < T; i++) if ([hh[i], ll[i], cc[i], vv[i]].every(Number.isFinite)) tp[i] = meanOf([hh[i],ll[i],cc[i]]);
      const out = new Array(T).fill(NaN);
      for (let i = w; i < T; i++) {
        const gain = new CompensatedSum(), loss = new CompensatedSum(); let ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (!Number.isFinite(tp[k]) || !Number.isFinite(tp[k - 1]) || !Number.isFinite(vv[k])) { ok = false; break; }
          const rmf = tp[k] * vv[k];
          if (tp[k] > tp[k - 1]) gain.add(rmf); else if (tp[k] < tp[k - 1]) loss.add(rmf);
        }
        if (!ok) continue;
        const pos = gain.value(), neg = loss.value();
        out[i] = (pos + neg === 0) ? 50 : numOut(100 * (pos / (pos + neg)));
      }
      return out;
    });
  } },
  vwap_rolling: { fn: (h, l, c, v, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c, v], ctx, ([hh, ll, cc, vv]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const price = [], weights = []; let ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (![hh[k], ll[k], cc[k], vv[k]].every(Number.isFinite)) { ok = false; break; }
          price.push(meanOf([hh[k],ll[k],cc[k]])); weights.push(vv[k]);
        }
        if (ok) out[i] = numOut(weightedMean(price,weights));
      }
      return out;
    });
  } },
  volume_oscillator: { fn: (v, fast, slow, ctx) => {
    assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1);
    return applyTS1(v, ctx, vv => { const a = smaArr(vv, fast), b = smaArr(vv, slow); return a.map((u, i) => (Number.isFinite(u) && Number.isFinite(b[i]) && b[i] !== 0 ? numOut(100 * (u - b[i]) / b[i]) : NaN)); });
  } },
  price_volume_corr: { fn: (c, v, w, ctx) => {
    assertWindow(w,'w',2);
    return applyTS2(c,v,ctx,(x,y)=>x.map((_,i)=>i<w-1 ? NaN : corrOf(x,y,i-w+1,i)));
  } },
  price_oi_corr: { fn: (c, oi, w, ctx) => technicalOps.price_volume_corr.fn(c, oi, w, ctx) },
  oi_change: { fn: (oi, lag, ctx) => { assertWindow(lag, 'lag', 1); return applyTS1(oi, ctx, v => v.map((val, i) => (i >= lag && Number.isFinite(val) && Number.isFinite(v[i - lag]) ? numOut(val - v[i - lag]) : NaN))); } },
  oi_pct_change: { fn: (oi, lag, ctx) => { assertWindow(lag, 'lag', 1); return applyTS1(oi, ctx, v => v.map((val, i) => (i >= lag && Number.isFinite(val) && Number.isFinite(v[i - lag]) && v[i - lag] !== 0 ? numOut(simpleReturn(val,v[i-lag])) : NaN))); } },
  macd_line: { fn: (x, fast, slow, ctx) => {
    assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1); if (fast >= slow) throw new OplibError('E_BAD_ARG', 'macd requires fast < slow');
    return applyTS1(x, ctx, v => { const a = emaVec(v, fast), b = emaVec(v, slow); return a.map((u, i) => (Number.isFinite(u) && Number.isFinite(b[i]) ? numOut(u - b[i]) : NaN)); });
  } },
  macd_signal: { fn: (x, fast, slow, sig, ctx) => {
    assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1); assertWindow(sig, 'sig', 1); if (fast >= slow) throw new OplibError('E_BAD_ARG', 'fast<slow');
    return applyTS1(x, ctx, v => { const a = emaVec(v, fast), b = emaVec(v, slow); const line = a.map((u, i) => (Number.isFinite(u) && Number.isFinite(b[i]) ? u - b[i] : NaN)); return emaVec(line, sig); });
  } },
  macd_hist: { fn: (x, fast, slow, sig, ctx) => {
    assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1); assertWindow(sig, 'sig', 1); if (fast >= slow) throw new OplibError('E_BAD_ARG', 'fast<slow');
    return applyTS1(x, ctx, v => {
      const a = emaVec(v, fast), b = emaVec(v, slow);
      const line = a.map((u, i) => (Number.isFinite(u) && Number.isFinite(b[i]) ? u - b[i] : NaN));
      const signal = emaVec(line, sig);
      return line.map((u, i) => (Number.isFinite(u) && Number.isFinite(signal[i]) ? numOut(u - signal[i]) : NaN));
    });
  } },
  ma_cross_up: { fn: (x, fast, slow, ctx) => {
    assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1);
    return applyTS1(x, ctx, v => { const a = smaArr(v, fast), b = smaArr(v, slow); return v.map((_, i) => (i > 0 && [a[i], b[i], a[i - 1], b[i - 1]].every(Number.isFinite) ? (a[i] > b[i] && a[i - 1] <= b[i - 1] ? 1 : 0) : NaN)); });
  } },
  ma_cross_down: { fn: (x, fast, slow, ctx) => {
    assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1);
    return applyTS1(x, ctx, v => { const a = smaArr(v, fast), b = smaArr(v, slow); return v.map((_, i) => (i > 0 && [a[i], b[i], a[i - 1], b[i - 1]].every(Number.isFinite) ? (a[i] < b[i] && a[i - 1] >= b[i - 1] ? 1 : 0) : NaN)); });
  } },
  ma_bull_stack: { fn: (x, w1, w2, w3, ctx) => {
    assertWindow(w1, 'w1', 1); assertWindow(w2, 'w2', 1); assertWindow(w3, 'w3', 1);
    return applyTS1(x, ctx, v => {
      const a = smaArr(v, w1), b = smaArr(v, w2), c = smaArr(v, w3);
      return v.map((_, i) => ([a[i], b[i], c[i]].every(Number.isFinite) ? (a[i] > b[i] && b[i] > c[i] ? 1 : 0) : NaN));
    });
  } },
  trix: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const e1 = emaVec(v, w), e2 = emaVec(e1, w), e3 = emaVec(e2, w);
      return e3.map((u, i) => (i > 0 && Number.isFinite(u) && Number.isFinite(e3[i - 1]) && e3[i - 1] !== 0 ? numOut(100 * simpleReturn(u,e3[i-1])) : NaN));
    });
  } },
  tsi: { fn: (x, lw, sw, ctx) => {
    assertWindow(lw, 'lw', 1); assertWindow(sw, 'sw', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, pc = new Array(T).fill(NaN), apc = new Array(T).fill(NaN);
      for (let i = 1; i < T; i++) if (Number.isFinite(v[i]) && Number.isFinite(v[i - 1]) && v[i - 1] !== 0) { pc[i] = simpleReturn(v[i],v[i-1]); apc[i] = Math.abs(pc[i]); }
      const e1 = emaVec(pc, lw), e2 = emaVec(e1, sw);
      const a1 = emaVec(apc, lw), a2 = emaVec(a1, sw);
      return e2.map((u, i) => (Number.isFinite(u) && Number.isFinite(a2[i]) ? (a2[i] === 0 ? 0 : numOut(100 * u / a2[i])) : NaN));
    });
  } },
  momentum: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => v.map((val, i) => (i >= w && Number.isFinite(val) && Number.isFinite(v[i - w]) && v[i - w] !== 0 ? numOut(simpleReturn(val,v[i-w])) : NaN))); } },
  mom_accel: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = 2 * w; i < T; i++) { if (![v[i], v[i - w], v[i - 2 * w]].every(Number.isFinite) || v[i - w] === 0 || v[i - 2 * w] === 0) continue; const m1 = simpleReturn(v[i],v[i-w]), m0 = simpleReturn(v[i-w],v[i-2*w]); o[i] = numOut(m1 - m0); } return o; });
  } },
  donchian_high: { fn: (h, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(h, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { let mx = -Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mx = Math.max(mx, v[k]); } if (ok) o[i] = mx; } return o; }); } },
  donchian_low: { fn: (l, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(l, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { let mn = Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mn = Math.min(mn, v[k]); } if (ok) o[i] = mn; } return o; }); } },
  donchian_mid: { fn: (h, l, w, ctx) => {
    assertWindow(w, 'w', 1);
    const a = technicalOps.donchian_high.fn(h, w, ctx), b = technicalOps.donchian_low.fn(l, w, ctx);
    return mapN([a, b], ctx, ([aa, bb]) => aa.map((u, i) => (Number.isFinite(u) && Number.isFinite(bb[i]) ? numOut((u + bb[i]) / 2) : NaN)));
  } },
  donchian_position: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 1);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let hi = -Infinity, lo = Infinity, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (![hh[k], ll[k], cc[k]].every(Number.isFinite)) { ok = false; break; } hi = Math.max(hi, hh[k]); lo = Math.min(lo, ll[k]); }
        if (ok) out[i] = hi === lo ? 0.5 : numOut((cc[i] - lo) / (hi - lo));
      }
      return out;
    });
  } },
  breakout_up: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w; i < T; i++) {
        let mx = -Infinity, ok = true;
        for (let k = i - w; k <= i - 1; k++) { if (!Number.isFinite(v[k]) || !Number.isFinite(v[i])) { ok = false; break; } mx = Math.max(mx, v[k]); }
        if (ok) out[i] = v[i] > mx ? 1 : 0;
      }
      return out;
    });
  } },
  breakout_down: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w; i < T; i++) {
        let mn = Infinity, ok = true;
        for (let k = i - w; k <= i - 1; k++) { if (!Number.isFinite(v[k]) || !Number.isFinite(v[i])) { ok = false; break; } mn = Math.min(mn, v[k]); }
        if (ok) out[i] = v[i] < mn ? 1 : 0;
      }
      return out;
    });
  } },
  false_breakout_up: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 1); assertWindow(k, 'k', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      const br = new Array(T).fill(false), lvl = new Array(T).fill(NaN);
      for (let i = w; i < T; i++) {
        let mx = -Infinity, ok = true;
        for (let j = i - w; j <= i - 1; j++) { if (!Number.isFinite(v[j]) || !Number.isFinite(v[i])) { ok = false; break; } mx = Math.max(mx, v[j]); }
        if (ok) { lvl[i] = mx; br[i] = v[i] > mx; }
      }
      for (let i = w; i < T; i++) {
        if (!Number.isFinite(v[i])) continue;
        let flag = 0;
        for (let s = Math.max(w, i - k + 1); s <= i - 1; s++) if (br[s] && Number.isFinite(lvl[s]) && v[i] < lvl[s]) { flag = 1; break; }
        out[i] = flag;
      }
      return out;
    });
  } },
  false_breakout_down: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 1); assertWindow(k, 'k', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      const br = new Array(T).fill(false), lvl = new Array(T).fill(NaN);
      for (let i = w; i < T; i++) {
        let mn = Infinity, ok = true;
        for (let j = i - w; j <= i - 1; j++) { if (!Number.isFinite(v[j]) || !Number.isFinite(v[i])) { ok = false; break; } mn = Math.min(mn, v[j]); }
        if (ok) { lvl[i] = mn; br[i] = v[i] < mn; }
      }
      for (let i = w; i < T; i++) {
        if (!Number.isFinite(v[i])) continue;
        let flag = 0;
        for (let s = Math.max(w, i - k + 1); s <= i - 1; s++) if (br[s] && Number.isFinite(lvl[s]) && v[i] > lvl[s]) { flag = 1; break; }
        out[i] = flag;
      }
      return out;
    });
  } },
  bearish_divergence: { fn: (p, ind, w, ctx) => {
    assertWindow(w, 'w', 2);
    // compare maxima: previous half vs recent half over last 2w bars
    return mapN([p, ind], ctx, ([pp, ii]) => {
      const T = pp.length, out = new Array(T).fill(NaN);
      for (let i = 2 * w - 1; i < T; i++) {
        let ok = true, pmax1 = -Infinity, pmax2 = -Infinity, imax1 = -Infinity, imax2 = -Infinity;
        for (let k = i - 2 * w + 1; k <= i - w; k++) { if (!Number.isFinite(pp[k]) || !Number.isFinite(ii[k])) { ok = false; break; } pmax1 = Math.max(pmax1, pp[k]); imax1 = Math.max(imax1, ii[k]); }
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(pp[k]) || !Number.isFinite(ii[k])) { ok = false; break; } pmax2 = Math.max(pmax2, pp[k]); imax2 = Math.max(imax2, ii[k]); }
        if (ok) out[i] = (pmax2 > pmax1 && imax2 < imax1) ? 1 : 0;
      }
      return out;
    });
  } },
  bullish_divergence: { fn: (p, ind, w, ctx) => {
    assertWindow(w, 'w', 2);
    return mapN([p, ind], ctx, ([pp, ii]) => {
      const T = pp.length, out = new Array(T).fill(NaN);
      for (let i = 2 * w - 1; i < T; i++) {
        let ok = true, pmin1 = Infinity, pmin2 = Infinity, imin1 = Infinity, imin2 = Infinity;
        for (let k = i - 2 * w + 1; k <= i - w; k++) { if (!Number.isFinite(pp[k]) || !Number.isFinite(ii[k])) { ok = false; break; } pmin1 = Math.min(pmin1, pp[k]); imin1 = Math.min(imin1, ii[k]); }
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(pp[k]) || !Number.isFinite(ii[k])) { ok = false; break; } pmin2 = Math.min(pmin2, pp[k]); imin2 = Math.min(imin2, ii[k]); }
        if (ok) out[i] = (pmin2 < pmin1 && imin2 > imin1) ? 1 : 0;
      }
      return out;
    });
  } },
  adx: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 2);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN);
      const tr = trArr(hh, ll, cc);
      const pdm = new Array(T).fill(NaN), mdm = new Array(T).fill(NaN);
      for (let i = 1; i < T; i++) {
        if (![hh[i], ll[i], hh[i - 1], ll[i - 1]].every(Number.isFinite)) continue;
        const up = hh[i] - hh[i - 1], dn = ll[i - 1] - ll[i];
        pdm[i] = up > dn && up > 0 ? up : 0;
        mdm[i] = dn > up && dn > 0 ? dn : 0;
      }
      const smTr = wilderFromArr(tr, w), smP = wilderFromArr(pdm, w), smM = wilderFromArr(mdm, w);
      const dx = new Array(T).fill(NaN);
      for (let i = 0; i < T; i++) {
        if (![smTr[i], smP[i], smM[i]].every(Number.isFinite) || smTr[i] === 0) continue;
        const pdi = 100 * smP[i] / smTr[i], mdi = 100 * smM[i] / smTr[i];
        dx[i] = pdi + mdi === 0 ? 0 : numOut(100 * Math.abs(pdi - mdi) / (pdi + mdi));
      }
      const a = wilderFromArr(dx, w);
      return a;
    });
  } },
  plus_di: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 2);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN), tr = trArr(hh, ll, cc), pdm = new Array(T).fill(NaN);
      for (let i = 1; i < T; i++) { if (![hh[i], ll[i], hh[i - 1], ll[i - 1]].every(Number.isFinite)) continue; const up = hh[i] - hh[i - 1], dn = ll[i - 1] - ll[i]; pdm[i] = up > dn && up > 0 ? up : 0; }
      const smTr = wilderFromArr(tr, w), smP = wilderFromArr(pdm, w);
      for (let i = 0; i < T; i++) if (Number.isFinite(smTr[i]) && smTr[i] !== 0 && Number.isFinite(smP[i])) out[i] = numOut(100 * smP[i] / smTr[i]);
      return out;
    });
  } },
  minus_di: { fn: (h, l, c, w, ctx) => {
    assertWindow(w, 'w', 2);
    return mapN([h, l, c], ctx, ([hh, ll, cc]) => {
      const T = cc.length, out = new Array(T).fill(NaN), tr = trArr(hh, ll, cc), mdm = new Array(T).fill(NaN);
      for (let i = 1; i < T; i++) { if (![hh[i], ll[i], hh[i - 1], ll[i - 1]].every(Number.isFinite)) continue; const up = hh[i] - hh[i - 1], dn = ll[i - 1] - ll[i]; mdm[i] = dn > up && dn > 0 ? dn : 0; }
      const smTr = wilderFromArr(tr, w), smM = wilderFromArr(mdm, w);
      for (let i = 0; i < T; i++) if (Number.isFinite(smTr[i]) && smTr[i] !== 0 && Number.isFinite(smM[i])) out[i] = numOut(100 * smM[i] / smTr[i]);
      return out;
    });
  } },
  aroon_up: { fn: (h, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(h, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let idx = -1, mx = -Infinity, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] > mx) { mx = v[k]; idx = k; } }
        if (ok) out[i] = numOut(100 * (idx - (i - w + 1)) / (w - 1));
      }
      return out;
    });
  } },
  aroon_down: { fn: (l, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(l, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let idx = -1, mn = Infinity, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] < mn) { mn = v[k]; idx = k; } }
        if (ok) out[i] = numOut(100 * (idx - (i - w + 1)) / (w - 1));
      }
      return out;
    });
  } },
};
