import { OplibError } from '../errors.mjs';
import { numOut, assertWindow } from '../util.mjs';
import { meanOf, varianceOf, quantileOf, medianOf, medianAbsDevOf, covarianceOf, normPpf, allFinite } from '../stats.mjs';
import { applyTS1, vecOrMat, seriesShape } from './timeseries.mjs';

function rowsOf(v) {
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'expected array');
  if (v.length && Array.isArray(v[0])) return { mat: true, T: v.length, rows: v };
  return { mat: false, T: v.length, rows: v.map(x => [x]) };
}
function outRows(mat, rows) { return mat ? rows : rows.map(r => r[0]); }

export const scaleOps = {
  ts_minmax: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let mn = Infinity, mx = -Infinity, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mn = Math.min(mn, v[k]); mx = Math.max(mx, v[k]); }
        if (ok) o[i] = mx === mn ? 0.5 : numOut((v[i] - mn) / (mx - mn));
      }
      return o;
    });
  } },
  ts_demean: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { const m = meanOf(v, i - w + 1, i); if (Number.isFinite(m) && Number.isFinite(v[i])) o[i] = numOut(v[i] - m); } return o; });
  } },
  winsorize_ts: { fn: (x, lo_q, hi_q, w, ctx) => {
    if (!(lo_q >= 0 && lo_q <= hi_q && hi_q <= 1)) throw new OplibError('E_BAD_ARG', 'need 0<=lo_q<=hi_q<=1');
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1;
        if (!allFinite(v, s, i)) continue;
        const arr = v.slice(s, i + 1).sort((a, b) => a - b);
        const lo = quantileOf(arr, 0, w - 1, lo_q), hi = quantileOf(arr, 0, w - 1, hi_q);
        o[i] = numOut(Math.min(hi, Math.max(lo, v[i])));
      }
      return o;
    });
  } },
  winsorize_cs: { fn: (x, lo_q, hi_q) => {
    if (!(lo_q >= 0 && lo_q <= hi_q && hi_q <= 1)) throw new OplibError('E_BAD_ARG', 'need 0<=lo_q<=hi_q<=1');
    const { mat, rows } = rowsOf(x);
    const out = rows.map(row => {
      const vals = row.filter(Number.isFinite).sort((a, b) => a - b);
      if (!vals.length) return row.map(() => NaN);
      const lo = quantileOf(vals, 0, vals.length - 1, lo_q), hi = quantileOf(vals, 0, vals.length - 1, hi_q);
      return row.map(v => (Number.isFinite(v) ? numOut(Math.min(hi, Math.max(lo, v))) : NaN));
    });
    return outRows(mat, out);
  } },
  winsorize_mad_ts: { fn: (x, k, w, ctx) => {
    assertWindow(w, 'w', 2); if (!(k > 0)) throw new OplibError('E_BAD_ARG', 'k>0');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1;
        if (!allFinite(v, s, i)) continue;
        const med = medianOf(v, s, i), mad = medianAbsDevOf(v, s, i);
        const lo = med - k * 1.4826 * mad, hi = med + k * 1.4826 * mad;
        o[i] = numOut(Math.min(hi, Math.max(lo, v[i])));
      }
      return o;
    });
  } },
  winsorize_mad_cs: { fn: (x, k) => {
    if (!(k > 0)) throw new OplibError('E_BAD_ARG', 'k>0');
    const { mat, rows } = rowsOf(x);
    const out = rows.map(row => {
      const vals = row.filter(Number.isFinite).sort((a, b) => a - b);
      if (!vals.length) return row.map(() => NaN);
      const med = medianOf(vals, 0, vals.length - 1), mad = medianAbsDevOf(vals, 0, vals.length - 1);
      const lo = med - k * 1.4826 * mad, hi = med + k * 1.4826 * mad;
      return row.map(v => (Number.isFinite(v) ? numOut(Math.min(hi, Math.max(lo, v))) : NaN));
    });
    return outRows(mat, out);
  } },
  ts_normal_score: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const cur = v[i]; if (!Number.isFinite(cur)) continue;
        let less = 0, eq = 0, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] < cur) less++; else if (v[k] === cur) eq++; }
        if (ok) { const p = (less + 0.5 * eq) / w; o[i] = numOut(normPpf(p)); }
      }
      return o;
    });
  } },
  orthogonality_resid: { fn: (y, x, w, ctx) => {
    // rolling OLS residual of y on x
    assertWindow(w, 'w', 2);
    const sy = vecOrMat(y, ctx), sx = vecOrMat(x, ctx);
    if (sy.T !== sx.T) throw new OplibError('E_SHAPE_MISMATCH', 'time mismatch');
    const T = sy.T, mat = sy.mat || sx.mat, N = mat ? (sy.mat ? sy.N : sx.N) : 1;
    const outCols = [];
    for (let j = 0; j < N; j++) {
      const yv = Array.from({ length: T }, (_, i) => sy.mat ? sy.data[i][j] : sy.data[0][i]);
      const xv = Array.from({ length: T }, (_, i) => sx.mat ? sx.data[i][j] : sx.data[0][i]);
      const o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const ys = yv.slice(i - w + 1, i + 1), xs = xv.slice(i - w + 1, i + 1);
        if (!ys.every(Number.isFinite) || !xs.every(Number.isFinite)) continue;
        const my = meanOf(ys, 0, w - 1), mx = meanOf(xs, 0, w - 1);
        let sxx = 0, sxy = 0;
        for (let k = 0; k < w; k++) { sxx += (xs[k] - mx) ** 2; sxy += (xs[k] - mx) * (ys[k] - my); }
        if (!(sxx > 0)) continue;
        const b = sxy / sxx, a = my - b * mx;
        o[i] = numOut(yv[i] - (a + b * xv[i]));
      }
      outCols.push(o);
    }
    if (!mat) return outCols[0];
    const out = new Array(T); for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = outCols[j][i]; out[i] = row; } return out;
  } },
  pca_score: { fn: (...args) => {
    // pca_score(w, x1, x2, ..., xk, ctx)
    const ctx = args[args.length - 1];
    const w = args[0];
    const xs = args.slice(1, -1);
    assertWindow(w, 'w', 2);
    if (xs.length < 2) throw new OplibError('E_BAD_ARG', 'pca_score needs at least 2 variables');
    const k = xs.length;
    const parsed = xs.map(v => vecOrMat(v, ctx));
    const T = parsed[0].T;
    for (const p of parsed) if (p.T !== T) throw new OplibError('E_SHAPE_MISMATCH', 'time mismatch');
    const mat = parsed.some(p => p.mat);
    const N = mat ? parsed.find(p => p.mat).N : 1;
    const outCols = [];
    for (let ent = 0; ent < N; ent++) {
      const cols = parsed.map(p => Array.from({ length: T }, (_, i) => p.mat ? p.data[i][ent] : p.data[0][i]));
      const o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1;
        if (!cols.every(c => allFinite(c, s, i))) continue;
        // standardize within window
        const means = cols.map(c => meanOf(c, s, i));
        const sds = cols.map((c, idx) => { const va = varianceOf(c, s, i, 1); return va >= 0 ? Math.sqrt(va) : NaN; });
        if (sds.some(sd => !(sd > 0))) continue;
        const z = cols.map((c, idx) => c.slice(s, i + 1).map(v => (v - means[idx]) / sds[idx]));
        // covariance matrix
        const C = Array.from({ length: k }, () => new Array(k).fill(0));
        for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) C[a][b] = covarianceOf(z[a], z[b], 0, w - 1, 1);
        const eig = jacobiLargest(C);
        if (!eig || !(eig.value > 0)) continue;
        let vec = eig.vector;
        const sum = vec.reduce((a, b) => a + b, 0);
        if (sum < 0 || (sum === 0 && vec[0] < 0)) vec = vec.map(v => -v);
        let score = 0;
        for (let a = 0; a < k; a++) score += vec[a] * z[a][w - 1];
        o[i] = numOut(score);
      }
      outCols.push(o);
    }
    if (!mat) return outCols[0];
    const out = new Array(T); for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = outCols[j][i]; out[i] = row; } return out;
  } },
};

function jacobiLargest(A) {
  const n = A.length;
  const a = A.map(r => r.slice());
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-28) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-18) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (a[i][i] > a[best][best]) best = i;
  return { value: a[best][best], vector: v.map(row => row[best]) };
}

// elementwise N-ary ops with broadcasting of scalars/vectors/matrices
export function applyN(arrays, fn) {
  if (arrays.length === 0) throw new OplibError('E_BAD_ARG', 'need at least one array');
  // determine shape
  let mat = false, T = null, N = null;
  for (const a of arrays) {
    if (typeof a === 'number') continue;
    if (!Array.isArray(a)) throw new OplibError('E_BAD_SHAPE', 'bad arg');
    const sh = seriesShape(a);
    if (sh === 'mat') {
      mat = true;
      if (T === null) { T = a.length; N = a[0].length; }
      else if (a.length !== T || a[0].length !== N) throw new OplibError('E_SHAPE_MISMATCH', 'shape mismatch');
    } else {
      if (T === null) { T = a.length; N = 1; }
      else if (a.length !== T) throw new OplibError('E_SHAPE_MISMATCH', 'length mismatch');
    }
  }
  if (T === null) return numOut(fn(arrays));
  const get = (a, i, j) => {
    if (typeof a === 'number') return a;
    if (Array.isArray(a[0])) return a[i][j];
    return a[i];
  };
  if (!mat) {
    const out = new Array(T);
    for (let i = 0; i < T; i++) out[i] = numOut(fn(arrays.map(a => get(a, i, 0))));
    return out;
  }
  const out = new Array(T);
  for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = numOut(fn(arrays.map(a => get(a, i, j)))); out[i] = row; }
  return out;
}

export const combineOps = {
  weighted_sum: { fn: (...args) => {
    const ctx = args[args.length - 1];
    const pairs = args.slice(0, -1);
    if (pairs.length < 2 || pairs.length % 2 !== 0) throw new OplibError('E_BAD_ARG', 'weighted_sum(x1,w1,x2,w2,...) expects value/weight pairs');
    const xs = [], ws = [];
    for (let i = 0; i < pairs.length; i += 2) {
      if (typeof pairs[i + 1] !== 'number' || !Number.isFinite(pairs[i + 1])) throw new OplibError('E_BAD_ARG', 'weight must be finite scalar');
      xs.push(pairs[i]); ws.push(pairs[i + 1]);
    }
    // validate series lengths against ctx.T where scalar
    let T = null;
    for (const x of xs) {
      if (typeof x === 'number') continue;
      if (Array.isArray(x)) { if (T === null) T = x.length; else if (x.length !== T) throw new OplibError('E_SHAPE_MISMATCH', 'weighted_sum length mismatch'); }
    }
    if (T === null) {
      let s = 0; for (let i = 0; i < xs.length; i++) s += ws[i] * xs[i];
      return numOut(s);
    }
    return applyN(xs, vals => {
      let s = 0;
      for (let i = 0; i < vals.length; i++) {
        if (!Number.isFinite(vals[i])) return NaN;
        s += ws[i] * vals[i];
      }
      return s;
    });
  } },
  mean_multi: { fn: (...args) => {
    const xs = args.slice(0, -1);
    if (xs.length < 2) throw new OplibError('E_BAD_ARG', 'mean_multi needs >=2 series');
    return applyN(xs, vals => {
      let s = 0;
      for (const v of vals) { if (!Number.isFinite(v)) return NaN; s += v; }
      return s / vals.length;
    });
  } },
  sum_multi: { fn: (...args) => {
    const xs = args.slice(0, -1);
    if (xs.length < 2) throw new OplibError('E_BAD_ARG', 'sum_multi needs >=2 series');
    return applyN(xs, vals => { let s = 0; for (const v of vals) { if (!Number.isFinite(v)) return NaN; s += v; } return s; });
  } },
  mean_z: { fn: (...args) => {
    // mean_z(w, x1, x2, ...): average of rolling z-scores over trailing w, strict
    const ctx = args[args.length - 1];
    const w = args[0];
    const xs = args.slice(1, -1);
    assertWindow(w, 'w', 2);
    if (xs.length < 2) throw new OplibError('E_BAD_ARG', 'mean_z needs >=2 series');
    const parsed = xs.map(v => vecOrMat(v, ctx));
    const T = parsed[0].T;
    for (const p of parsed) if (p.T !== T) throw new OplibError('E_SHAPE_MISMATCH', 'time mismatch');
    const mat = parsed.some(p => p.mat), N = mat ? parsed.find(p => p.mat).N : 1;
    const cols = [];
    for (let j = 0; j < N; j++) {
      const ss = parsed.map(p => Array.from({ length: T }, (_, i) => p.mat ? p.data[i][j] : p.data[0][i]));
      const o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1;
        let ok = true, acc = 0;
        for (const c of ss) {
          if (!allFinite(c, s, i)) { ok = false; break; }
          const m = meanOf(c, s, i), va = varianceOf(c, s, i, 1);
          if (!(va > 0)) { ok = false; break; }
          acc += (c[i] - m) / Math.sqrt(va);
        }
        if (ok) o[i] = numOut(acc / ss.length);
      }
      cols.push(o);
    }
    if (!mat) return cols[0];
    const out = new Array(T); for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = cols[j][i]; out[i] = row; } return out;
  } },
};
