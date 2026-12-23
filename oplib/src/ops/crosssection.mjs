import { OplibError } from '../errors.mjs';
import { numOut } from '../util.mjs';
import { meanOf, stdOf, centeredSamples, quantileOf, corrOf, medianSorted, qrResidual, neumaierSum, mappedSum, powerIncrement } from '../stats.mjs';

// Cross-sectional ops operate on each date independently.
// Data shape: matrix [T][N] (panel) or vector [T] treated as N=1 per date.
function asRows(v) {
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'cs operator requires series/panel');
  if (v.length === 0) return { mat: false, T: 0, rows: [] };
  if (Array.isArray(v[0])) return { mat: true, T: v.length, rows: v };
  return { mat: false, T: v.length, rows: v.map(x => [x]) };
}
function fromRows(mat, rows) {
  if (!mat) return rows.map(r => Array.isArray(r) ? r[0] : r);
  return rows;
}
function validVals(row) {
  const vals = [];
  for (const x of row) if (Number.isFinite(x)) vals.push(x);
  return vals;
}
function normalizedMagnitudes(row) {
  const vals = validVals(row).map(Math.abs);
  const scale = vals.reduce((max,v)=>Math.max(max,v),0);
  return scale > 0 ? vals.map(v=>v/scale) : vals;
}
function mapCS(v, fn) {
  const { mat, rows } = asRows(v);
  return fromRows(mat, rows.map(fn));
}
function mapCS2(a, b, fn) {
  const A = asRows(a), B = asRows(b);
  if (A.T !== B.T) throw new OplibError('E_SHAPE_MISMATCH', `time length mismatch ${A.T} vs ${B.T}`);
  const N = Math.max(A.rows[0]?.length ?? 0, B.rows[0]?.length ?? 0);
  const mat = A.mat || B.mat;
  const rows = [];
  for (let i = 0; i < A.T; i++) {
    const ra = A.rows[i], rb = B.rows[i];
    if (ra.length !== rb.length) throw new OplibError('E_SHAPE_MISMATCH', 'cs entity mismatch');
    rows.push(fn(ra, rb));
  }
  return fromRows(mat, rows);
}
function rankRow(row) {
  // returns {ranks, n}; NaN for missing; average ranks 1..n
  const idx = [];
  for (let i = 0; i < row.length; i++) if (Number.isFinite(row[i])) idx.push(i);
  const n = idx.length;
  const ranks = new Array(row.length).fill(NaN);
  idx.sort((a, b) => row[a] - row[b]);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && row[idx[j + 1]] === row[idx[i]]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[idx[k]] = avg;
    i = j + 1;
  }
  return { ranks, n };
}
function standardize(values) {
  const centered = centeredSamples(values,0,values.length-1);
  if (!centered || values.length <= 1) return values.map(()=>NaN);
  const x = centered.values;
  const sd = Math.sqrt(mappedSum(0,x.length-1,i=>x[i]**2)/(x.length-1));
  return x.map(v=>sd > 0 ? v/sd : NaN);
}
function groupStat(x, group, mode) {
  const X = asRows(x), G = asRows(group);
  if (X.T !== G.T) throw new OplibError('E_SHAPE_MISMATCH', 'x/group time mismatch');
  const mat = X.mat || G.mat;
  const rows = [];
  for (let i = 0; i < X.T; i++) {
    const rx = X.rows[i], rg = G.rows[i];
    if (rx.length !== rg.length) throw new OplibError('E_SHAPE_MISMATCH', 'x/group entity mismatch');
    const buckets = new Map();
    for (let j = 0; j < rx.length; j++) {
      if (!Number.isFinite(rx[j]) || !Number.isFinite(rg[j])) continue;
      const key = rg[j];
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(j);
    }
    const out = new Array(rx.length).fill(NaN);
    for (const idxs of buckets.values()) {
      const vals = idxs.map(j => rx[j]);
      if (mode === 'demean') {
        const m = meanOf(vals);
        idxs.forEach((j, k) => { out[j] = numOut(vals[k] - m); });
      } else if (mode === 'zscore') {
        if (vals.length < 2) continue;
        const normalized = standardize(vals);
        idxs.forEach((j, k) => { out[j] = normalized[k]; });
      }
    }
    rows.push(out);
  }
  return fromRows(mat, rows);
}

export const crossSectionOps = {
  cs_mean: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? numOut(meanOf(v)) : NaN; }) },
  cs_sum: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? numOut(neumaierSum(v)) : NaN; }) },
  cs_median: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(medianSorted(v)); }) },
  cs_min: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? Math.min(...v) : NaN; }) },
  cs_max: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? Math.max(...v) : NaN; }) },
  cs_range: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? numOut(Math.max(...v) - Math.min(...v)) : NaN; }) },
  cs_quantile: { fn: (x, q) => { if (!(q >= 0 && q <= 1)) throw new OplibError('E_BAD_ARG', 'q in [0,1]'); return mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(quantileOf(v, 0, v.length - 1, q)); }); } },
  cs_std: { fn: (x, ddof = 1) => mapCS(x, row => {
    const v = validVals(row);
    return numOut(stdOf(v,0,v.length-1,ddof));
  }) },
  cs_rank: { fn: (x) => mapCS(x, row => rankRow(row).ranks) },
  cs_pct: { fn: (x) => mapCS(x, row => { const { ranks, n } = rankRow(row); if (n === 0) return row.map(() => NaN); if (n === 1) return row.map(v => (Number.isFinite(v) ? 0.5 : NaN)); return ranks.map(r => (Number.isFinite(r) ? numOut((r - 1) / (n - 1)) : NaN)); }) },
  cs_demean: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return row.map(() => NaN); const m = meanOf(v); return row.map(val => (Number.isFinite(val) ? numOut(val - m) : NaN)); }) },
  cs_zscore: { fn: (x) => mapCS(x, row => {
    const scores = standardize(validVals(row));
    let i = 0;
    return row.map(v=>Number.isFinite(v) ? scores[i++] : NaN);
  }) },
  cs_dispersion: { fn: (x) => mapCS(x, row => {
    const v = validVals(row), mean = meanOf(v);
    return mean === 0 ? NaN : numOut(stdOf(v,0,v.length-1)/Math.abs(mean));
  }) },
  cs_iqr: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(quantileOf(v, 0, v.length - 1, 0.75) - quantileOf(v, 0, v.length - 1, 0.25)); }) },
  cs_high_low_spread: { fn: (x, p) => { if (!(p > 0 && p <= 0.5)) throw new OplibError('E_BAD_ARG', 'p in (0,0.5]'); return mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(quantileOf(v, 0, v.length - 1, 1 - p) - quantileOf(v, 0, v.length - 1, p)); }); } },
  cs_concentration: { fn: (x) => mapCS(x, row => { const v = normalizedMagnitudes(row); const s = neumaierSum(v); if (v.length === 0 || s === 0) return NaN; return numOut(mappedSum(0,v.length-1,i=>(v[i]/s)**2)); }) },
  cs_breadth: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; return v.filter(val => val > 0).length / v.length; }) },
  cs_top_contribution: { fn: (x, p) => { if (!(p > 0 && p <= 1)) throw new OplibError('E_BAD_ARG', 'p in (0,1]'); return mapCS(x, row => { const v = normalizedMagnitudes(row); const s = neumaierSum(v); if (!v.length || s === 0) return NaN; v.sort((a, b) => b - a); const k = Math.max(1, Math.floor(v.length * p)); const acc = neumaierSum(v,0,k-1); return numOut(acc / s); }); } },
  cs_tail_contribution: { fn: (x, p) => crossSectionOps.cs_top_contribution.fn(x, p) },
  cs_group_demean: { fn: (x, group) => groupStat(x, group, 'demean') },
  cs_group_zscore: { fn: (x, group) => groupStat(x, group, 'zscore') },
  cs_industry_neutral: { fn: (x, group) => groupStat(x, group, 'demean') },
  cs_rank_corr: { fn: (a, b) => mapCS2(a, b, (ra, rb) => {
    const n = ra.length, out = new Array(n).fill(NaN);
    const idx = [];
    for (let i = 0; i < n; i++) if (Number.isFinite(ra[i]) && Number.isFinite(rb[i])) idx.push(i);
    if (idx.length < 3) return out;
    const xa = idx.map(i => ra[i]), xb = idx.map(i => rb[i]);
    const { ranks: rka, n: na } = rankRow(xa); const { ranks: rkb } = rankRow(xb);
    const r = corrOf(rka, rkb, 0, na - 1);
    if (!Number.isFinite(r)) return out;
    // constant cross-section correlation is NaN by corrOf; broadcast same rank corr to valid entries
    idx.forEach((i, k) => { out[i] = numOut(r); });
    // Note: cs_rank_corr returns scalar per date placed in every valid cell (all equal); use cs_rank_corr_scalar? documented.
    return out;
  }) },
  cs_resid: { fn: (y, x) => mapCS2(y, x, (ry, rx) => {
    const n = ry.length, out = new Array(n).fill(NaN);
    const idx = [];
    for (let i = 0; i < n; i++) if (Number.isFinite(ry[i]) && Number.isFinite(rx[i])) idx.push(i);
    if (idx.length < 3) return out;
    const residuals = qrResidual(idx.map(i=>ry[i]),[idx.map(i=>rx[i])]);
    if (residuals) idx.forEach((i,k)=> { out[i] = numOut(residuals[k]); });
    return out;
  }) },
  cs_resid2: { fn: (y, x1, x2) => mapCS2(y, x1, (ry, rx1) => {
    // x2 handled separately below via wrapper? Not possible with mapCS2; use custom triple
    throw new OplibError('E_NOT_IMPLEMENTED', 'use cs_resid2_triple');
  }) },
};

// two-regressor cross-sectional residual
crossSectionOps.cs_resid2 = { fn: (y, x1, x2) => {
  const Y = asRows(y), X1 = asRows(x1), X2 = asRows(x2);
  if (Y.T !== X1.T || Y.T !== X2.T) throw new OplibError('E_SHAPE_MISMATCH', 'cs_resid2 time mismatch');
  const mat = Y.mat || X1.mat || X2.mat;
  const rows = [];
  for (let i = 0; i < Y.T; i++) {
    const ry = Y.rows[i], r1 = X1.rows[i], r2 = X2.rows[i];
    if (r1.length !== ry.length || r2.length !== ry.length) throw new OplibError('E_SHAPE_MISMATCH', 'cs entity mismatch');
    const N = ry.length, out = new Array(N).fill(NaN);
    const idx = [];
    for (let j = 0; j < N; j++) if (Number.isFinite(ry[j]) && Number.isFinite(r1[j]) && Number.isFinite(r2[j])) idx.push(j);
    if (idx.length < 4) { rows.push(out); continue; }
    const residuals = qrResidual(idx.map(j=>ry[j]),[idx.map(j=>r1[j]),idx.map(j=>r2[j])]);
    if (residuals) idx.forEach((j,k)=> { out[j] = numOut(residuals[k]); });
    rows.push(out);
  }
  return fromRows(mat, rows);
} };

function mapAny(v, fn) {
  if (typeof v === 'number') return numOut(fn(v));
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'expected number or array');
  if (v.length && Array.isArray(v[0])) return v.map(row => row.map(x => numOut(fn(x))));
  return v.map(x => numOut(fn(x)));
}
function mapAny2(a, b, fn) {
  if (typeof a === 'number' && typeof b === 'number') return numOut(fn(a, b));
  if (typeof a === 'number') return mapAny(b, y => fn(a, y));
  if (typeof b === 'number') return mapAny(a, x => fn(x, b));
  if (!Array.isArray(a) || !Array.isArray(b)) throw new OplibError('E_BAD_SHAPE', 'expected arrays');
  if (a.length !== b.length) throw new OplibError('E_SHAPE_MISMATCH', 'length mismatch');
  const am = a.length > 0 && Array.isArray(a[0]), bm = b.length > 0 && Array.isArray(b[0]);
  if (am && bm) return a.map((row, i) => row.map((x, j) => numOut(fn(x, b[i][j]))));
  if (am && !bm) return a.map((row, i) => row.map(x => numOut(fn(x, b[i]))));
  if (!am && bm) return b.map((row, i) => row.map(y => numOut(fn(a[i], y))));
  return a.map((x, i) => numOut(fn(x, b[i])));
}
export const distributionOps = {
  signed_log: { fn: (x) => mapAny(x, v => (Number.isFinite(v) ? Math.sign(v) * Math.log1p(Math.abs(v)) : NaN)) },
  box_cox: { fn: (x, lambda) => {
    if (typeof lambda !== 'number' || !Number.isFinite(lambda)) throw new OplibError('E_BAD_ARG', 'lambda scalar');
    return mapAny(x, v => {
      if (!Number.isFinite(v) || v <= 0) return NaN;
      return powerIncrement(Math.log(v),lambda);
    });
  } },
  yeo_johnson: { fn: (x, lambda) => {
    if (typeof lambda !== 'number' || !Number.isFinite(lambda)) throw new OplibError('E_BAD_ARG', 'lambda scalar');
    return mapAny(x, v => {
      if (!Number.isFinite(v)) return NaN;
      return v >= 0 ? powerIncrement(Math.log1p(v),lambda) : -powerIncrement(Math.log1p(-v),2-lambda);
    });
  } },
  normal_score: { fn: (p) => mapAny(p, v => (Number.isFinite(v) && v > 0 && v < 1 ? NORMPPF(v) : NaN)) },
  probit: { fn: (p) => mapAny(p, v => (Number.isFinite(v) && v > 0 && v < 1 ? NORMPPF(v) : NaN)) },
  norm_cdf: { fn: (x) => mapAny(x, v => (Number.isFinite(v) ? NORMCDF(v) : NaN)) },
  zscore_fixed: { fn: (x, mu, sigma) => { if (!(sigma > 0)) throw new OplibError('E_BAD_ARG', 'sigma>0'); return mapAny(x, v => (Number.isFinite(v) ? (v - mu) / sigma : NaN)); } },
  bin_equal_width: { fn: (x, lo, hi, k) => {
    if (!(hi > lo) || !Number.isInteger(k) || k < 2) throw new OplibError('E_BAD_ARG', 'need hi>lo, integer k>=2');
    return mapAny(x, v => {
      if (!Number.isFinite(v)) return NaN;
      let b = Math.floor((v - lo) / (hi - lo) * k);
      if (b < 0) b = 0; if (b >= k) b = k - 1;
      return b;
    });
  } },
  cross_above: { fn: (a, b) => {
    const A = asRows(a), B = asRows(b);
    if (A.T !== B.T) throw new OplibError('E_SHAPE_MISMATCH', 'time mismatch');
    const rows = [];
    for (let i = 0; i < A.T; i++) {
      const ra = A.rows[i], rb = B.rows[i], out = new Array(ra.length).fill(NaN);
      if (ra.length !== rb.length) throw new OplibError('E_SHAPE_MISMATCH', 'crossing entity mismatch');
      if (i === 0) {
        for (let j = 0; j < ra.length; j++) if (Number.isFinite(ra[j]) && Number.isFinite(rb[j])) out[j] = 0;
      } else {
        const pa = A.rows[i - 1], pb = B.rows[i - 1];
        for (let j = 0; j < ra.length; j++) if ([ra[j], rb[j], pa[j], pb[j]].every(Number.isFinite)) out[j] = (ra[j] > rb[j] && pa[j] <= pb[j]) ? 1 : 0;
      }
      rows.push(out);
    }
    return fromRows(A.mat || B.mat, rows);
  } },
  cross_below: { fn: (a, b) => {
    const A = asRows(a), B = asRows(b);
    if (A.T !== B.T) throw new OplibError('E_SHAPE_MISMATCH', 'time mismatch');
    const rows = [];
    for (let i = 0; i < A.T; i++) {
      const ra = A.rows[i], rb = B.rows[i], out = new Array(ra.length).fill(NaN);
      if (ra.length !== rb.length) throw new OplibError('E_SHAPE_MISMATCH', 'crossing entity mismatch');
      if (i === 0) {
        for (let j = 0; j < ra.length; j++) if (Number.isFinite(ra[j]) && Number.isFinite(rb[j])) out[j] = 0;
      } else {
        const pa = A.rows[i - 1], pb = B.rows[i - 1];
        for (let j = 0; j < ra.length; j++) if ([ra[j], rb[j], pa[j], pb[j]].every(Number.isFinite)) out[j] = (ra[j] < rb[j] && pa[j] >= pb[j]) ? 1 : 0;
      }
      rows.push(out);
    }
    return fromRows(A.mat || B.mat, rows);
  } },
};
import { normPpf as NORMPPF, normCdf as NORMCDF } from '../stats.mjs';
