import { OplibError } from '../errors.mjs';
import { largestSymmetricEigenpair } from '../linear-algebra.mjs';
import { numOut, assertWindow } from '../util.mjs';
import { meanOf, quantileOf, medianOf, medianAbsDevOf, corrOf, olsRange, standardizedSamples, normPpf, allFinite, neumaierSum, sumProducts, zscoreOf } from '../stats.mjs';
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
        const fit = olsRange(ys,xs,0,w-1);
        if (fit?.sxx > 0) o[i] = numOut(fit.residual);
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
        const z = cols.map(c=>standardizedSamples(c,s,i));
        if (z.some(c=>!c)) continue;
        const C = Array.from({ length:k },()=>new Array(k).fill(0));
        for (let a=0; a<k; a++) {
          C[a][a]=1;
          for (let b=a+1; b<k; b++) C[a][b]=C[b][a]=corrOf(cols[a],cols[b],s,i);
        }
        if (k===2) {
          const r=C[0][1];
          if (Number.isFinite(r) && Math.abs(r)>Number.EPSILON*w) {
            o[i]=numOut((z[0].at(-1)+Math.sign(r)*z[1].at(-1))/Math.SQRT2);
          }
          continue;
        }
        const eig = largestSymmetricEigenpair(C,w);
        if (!eig || !(eig.value > 0)) continue;
        let vec = eig.vector;
        const sum = neumaierSum(vec);
        if (sum < 0 || (sum === 0 && vec[0] < 0)) vec = vec.map(v => -v);
        o[i] = numOut(sumProducts(vec,z.map(c=>c.at(-1))));
      }
      outCols.push(o);
    }
    if (!mat) return outCols[0];
    const out = new Array(T); for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = outCols[j][i]; out[i] = row; } return out;
  } },
};

// elementwise N-ary ops with broadcasting of scalars/vectors/matrices
export function applyN(arrays, fn) {
  if (arrays.length === 0) throw new OplibError('E_BAD_ARG', 'need at least one array');
  // determine shape
  let mat = false, T = null, N = null;
  for (const a of arrays) {
    if (typeof a === 'number') continue;
    if (!Array.isArray(a)) throw new OplibError('E_BAD_SHAPE', 'bad arg');
    if (T === null) T = a.length;
    else if (a.length !== T) throw new OplibError('E_SHAPE_MISMATCH', 'length mismatch');
    const sh = seriesShape(a);
    if (sh === 'mat') {
      mat = true;
      if (N === null) N = a[0].length;
      else if (a[0].length !== N) throw new OplibError('E_SHAPE_MISMATCH', 'shape mismatch');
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
    const pairs = args.slice(0, -1);
    if (pairs.length < 2 || pairs.length % 2 !== 0) throw new OplibError('E_BAD_ARG', 'weighted_sum(x1,w1,x2,w2,...) expects value/weight pairs');
    const xs = [], ws = [];
    for (let i = 0; i < pairs.length; i += 2) {
      if (typeof pairs[i + 1] !== 'number' || !Number.isFinite(pairs[i + 1])) throw new OplibError('E_BAD_ARG', 'weight must be finite scalar');
      xs.push(pairs[i]); ws.push(pairs[i + 1]);
    }
    return applyN(xs, vals => sumProducts(vals,ws));
  } },
  mean_multi: { fn: (...args) => {
    const xs = args.slice(0, -1);
    if (xs.length < 2) throw new OplibError('E_BAD_ARG', 'mean_multi needs >=2 series');
    return applyN(xs,meanOf);
  } },
  sum_multi: { fn: (...args) => {
    const xs = args.slice(0, -1);
    if (xs.length < 2) throw new OplibError('E_BAD_ARG', 'sum_multi needs >=2 series');
    return applyN(xs,neumaierSum);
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
        o[i] = numOut(meanOf(ss.map(c=>zscoreOf(c,s,i))));
      }
      cols.push(o);
    }
    if (!mat) return cols[0];
    const out = new Array(T); for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = cols[j][i]; out[i] = row; } return out;
  } },
};
