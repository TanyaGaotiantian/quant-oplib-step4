import { OplibError } from '../errors.mjs';
import { numOut } from '../util.mjs';
import { meanOf, varianceOf, quantileOf, medianOf, corrOf, medianSorted } from '../stats.mjs';

// Cross-sectional ops operate on each date independently.
// Data shape: matrix [T][N] (panel) or vector [T] treated as N=1 per date.
function asRows(v) {
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'cs operator requires series/panel');
  if (v.length === 0) return { mat: false, T: 0, rows: [] };
  if (Array.isArray(v[0])) return { mat: true, T: v.length, rows: v };
  return { mat: false, T: v.length, rows: v.map(x => [x]) };
}
function fromRows(mat, rows) {
  if (!mat) return rows.map(r => r[0]);
  return rows;
}
function validVals(row) {
  const vals = [];
  for (const x of row) if (Number.isFinite(x)) vals.push(x);
  return vals;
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
        const m = vals.reduce((a, b) => a + b, 0) / vals.length;
        idxs.forEach((j, k) => { out[j] = numOut(vals[k] - m); });
      } else if (mode === 'zscore') {
        if (vals.length < 2) continue;
        const m = vals.reduce((a, b) => a + b, 0) / vals.length;
        const va = vals.reduce((a, b) => a + (b - m) * (b - m), 0) / (vals.length - 1);
        if (va > 0) idxs.forEach((j, k) => { out[j] = numOut((vals[k] - m) / Math.sqrt(va)); });
      }
    }
    rows.push(out);
  }
  return fromRows(mat, rows);
}

export const crossSectionOps = {
  cs_mean: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? numOut(v.reduce((a, b) => a + b, 0) / v.length) : NaN; }) },
  cs_sum: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? numOut(v.reduce((a, b) => a + b, 0)) : NaN; }) },
  cs_median: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(medianSorted(v)); }) },
  cs_min: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? Math.min(...v) : NaN; }) },
  cs_max: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? Math.max(...v) : NaN; }) },
  cs_range: { fn: (x) => mapCS(x, row => { const v = validVals(row); return v.length ? numOut(Math.max(...v) - Math.min(...v)) : NaN; }) },
  cs_quantile: { fn: (x, q) => { if (!(q >= 0 && q <= 1)) throw new OplibError('E_BAD_ARG', 'q in [0,1]'); return mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(quantileOf(v, 0, v.length - 1, q)); }); } },
  cs_std: { fn: (x, ddof = 1) => { if (ddof !== 0 && ddof !== 1) throw new OplibError('E_BAD_ARG', 'ddof 0/1'); return mapCS(x, row => { const v = validVals(row); if (v.length - ddof <= 0) return NaN; const va = varianceOf(v, 0, v.length - 1, ddof); return va >= 0 ? numOut(Math.sqrt(va)) : NaN; }); } },
  cs_rank: { fn: (x) => mapCS(x, row => rankRow(row).ranks) },
  cs_pct: { fn: (x) => mapCS(x, row => { const { ranks, n } = rankRow(row); if (n === 0) return row.map(() => NaN); if (n === 1) return row.map(v => (Number.isFinite(v) ? 0.5 : NaN)); return ranks.map(r => (Number.isFinite(r) ? numOut((r - 1) / (n - 1)) : NaN)); }) },
  cs_demean: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return row.map(() => NaN); const m = v.reduce((a, b) => a + b, 0) / v.length; return row.map(val => (Number.isFinite(val) ? numOut(val - m) : NaN)); }) },
  cs_zscore: { fn: (x) => mapCS(x, row => { const v = validVals(row); const out = row.map(() => NaN); if (v.length < 2) return out; const m = v.reduce((a, b) => a + b, 0) / v.length; const va = varianceOf(v, 0, v.length - 1, 1); if (!(va > 0)) return out; const sd = Math.sqrt(va); return row.map(val => (Number.isFinite(val) ? numOut((val - m) / sd) : NaN)); }) },
  cs_dispersion: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (v.length < 2) return NaN; const m = v.reduce((a, b) => a + b, 0) / v.length; const va = varianceOf(v, 0, v.length - 1, 1); if (!(va >= 0) || m === 0) return NaN; return numOut(Math.sqrt(va) / Math.abs(m)); }) },
  cs_iqr: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(quantileOf(v, 0, v.length - 1, 0.75) - quantileOf(v, 0, v.length - 1, 0.25)); }) },
  cs_high_low_spread: { fn: (x, p) => { if (!(p > 0 && p <= 0.5)) throw new OplibError('E_BAD_ARG', 'p in (0,0.5]'); return mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; v.sort((a, b) => a - b); return numOut(quantileOf(v, 0, v.length - 1, 1 - p) - quantileOf(v, 0, v.length - 1, p)); }); } },
  cs_concentration: { fn: (x) => mapCS(x, row => { const v = validVals(row).map(Math.abs); const s = v.reduce((a, b) => a + b, 0); if (v.length === 0 || s === 0) return NaN; return numOut(v.reduce((a, b) => a + (b / s) * (b / s), 0)); }) },
  cs_breadth: { fn: (x) => mapCS(x, row => { const v = validVals(row); if (!v.length) return NaN; return v.filter(val => val > 0).length / v.length; }) },
  cs_top_contribution: { fn: (x, p) => { if (!(p > 0 && p <= 1)) throw new OplibError('E_BAD_ARG', 'p in (0,1]'); return mapCS(x, row => { const v = validVals(row).map(Math.abs); const s = v.reduce((a, b) => a + b, 0); if (!v.length || s === 0) return NaN; v.sort((a, b) => b - a); const k = Math.max(1, Math.floor(v.length * p)); let acc = 0; for (let i = 0; i < k; i++) acc += v[i]; return numOut(acc / s); }); } },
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
    const xs = idx.map(i => rx[i]), ys = idx.map(i => ry[i]);
    const m = idx.length;
    const mx = xs.reduce((a, b) => a + b, 0) / m, my = ys.reduce((a, b) => a + b, 0) / m;
    let sxx = 0, sxy = 0;
    for (let k = 0; k < m; k++) { sxx += (xs[k] - mx) ** 2; sxy += (xs[k] - mx) * (ys[k] - my); }
    if (!(sxx > 0)) return out;
    const b = sxy / sxx, a = my - b * mx;
    idx.forEach(i => { out[i] = numOut(ry[i] - (a + b * rx[i])); });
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
    const N = ry.length, out = new Array(N).fill(NaN);
    const idx = [];
    for (let j = 0; j < N; j++) if (Number.isFinite(ry[j]) && Number.isFinite(r1[j]) && Number.isFinite(r2[j])) idx.push(j);
    if (idx.length < 4) { rows.push(out); continue; }
    const m = idx.length;
    // normal equations for [1, x1, x2]
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const b = [0, 0, 0];
    for (const j of idx) {
      const v = [1, r1[j], r2[j]];
      for (let a = 0; a < 3; a++) { b[a] += v[a] * ry[j]; for (let c = 0; c < 3; c++) A[a][c] += v[a] * v[c]; }
    }
    const sol = solve3(A, b);
    if (!sol) { rows.push(out); continue; }
    for (const j of idx) out[j] = numOut(ry[j] - (sol[0] + sol[1] * r1[j] + sol[2] * r2[j]));
    rows.push(out);
  }
  return fromRows(mat, rows);
} };
function solve3(A, b) {
  // Gaussian elimination with partial pivoting
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-14) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < 3; r++) {
      const f = M[r][c] / M[c][c];
      if (f === 0) continue;
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(3);
  for (let r = 2; r >= 0; r--) {
    let s = M[r][3];
    for (let k = r + 1; k < 3; k++) s -= M[r][k] * x[k];
    if (Math.abs(M[r][r]) < 1e-14) return null;
    x[r] = s / M[r][r];
  }
  return x;
}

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
      if (lambda === 0) return Math.log(v);
      return (Math.pow(v, lambda) - 1) / lambda;
    });
  } },
  yeo_johnson: { fn: (x, lambda) => {
    if (typeof lambda !== 'number' || !Number.isFinite(lambda)) throw new OplibError('E_BAD_ARG', 'lambda scalar');
    return mapAny(x, v => {
      if (!Number.isFinite(v)) return NaN;
      if (v >= 0) return lambda === 0 ? Math.log1p(v) : (Math.pow(v + 1, lambda) - 1) / lambda;
      return lambda === 2 ? -Math.log1p(-v) : -(Math.pow(1 - v, 2 - lambda) - 1) / (2 - lambda);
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
