import { OplibError } from '../errors.mjs';
import { mapUnary, mapBinary, numOut, assertWindow, assertScalar } from '../util.mjs';
import {
  meanOf, sumOf, varianceOf, quantileOf, medianOf, madAboutMean, medianAbsDevOf,
  allFinite, corrOf, covarianceOf, olsRange, skewOf, kurtOf, normPpf, quantileSorted,
} from '../stats.mjs';

// ---------- shape helpers ----------
export function seriesShape(v, ctx) {
  if (typeof v === 'number') return 'scalar';
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'expected number or array');
  if (v.length === 0) return 'vec';
  return Array.isArray(v[0]) ? 'mat' : 'vec';
}
export function seriesLen(v, ctx) {
  const sh = seriesShape(v, ctx);
  if (sh === 'scalar') {
    if (!Number.isInteger(ctx?.T)) throw new OplibError('E_NEED_CTX', 'scalar series arg requires ctx.T');
    return ctx.T;
  }
  return v.length;
}
export function toVec(v, T, name = 'series') {
  if (typeof v === 'number') return new Array(T).fill(v);
  if (Array.isArray(v) && v.length === T && (v.length === 0 || typeof v[0] === 'number')) return v;
  throw new OplibError('E_SHAPE_MISMATCH', `${name}: expected series of length ${T}`);
}
export function vecOrMat(v, ctx) {
  const sh = seriesShape(v, ctx);
  const T = seriesLen(v, ctx);
  if (sh === 'mat') return { mat: true, T, N: v[0]?.length ?? 0, data: v };
  return { mat: false, T, N: 1, data: [toVec(v, T)] };
}
export function applyTS1(x, ctx, fn) {
  const s = vecOrMat(x, ctx);
  if (!s.mat) return fn(s.data[0]);
  const T = s.T, N = s.N;
  const cols = [];
  for (let j = 0; j < N; j++) {
    const col = new Array(T);
    for (let i = 0; i < T; i++) col[i] = s.data[i][j];
    cols.push(fn(col));
  }
  const out = new Array(T);
  for (let i = 0; i < T; i++) {
    const row = new Array(N);
    for (let j = 0; j < N; j++) row[j] = cols[j][i];
    out[i] = row;
  }
  return out;
}
export function applyTS2(a, b, ctx, fn) {
  const sa = vecOrMat(a, ctx), sb = vecOrMat(b, ctx);
  if (sa.T !== sb.T) throw new OplibError('E_SHAPE_MISMATCH', `time length mismatch ${sa.T} vs ${sb.T}`);
  const T = sa.T;
  const mat = sa.mat || sb.mat;
  if (!mat) return fn(sa.data[0], sb.data[0]);
  const N = sa.mat ? sa.N : sb.N;
  if (sa.mat && sb.mat && sa.N !== sb.N) throw new OplibError('E_SHAPE_MISMATCH', `entity length mismatch ${sa.N} vs ${sb.N}`);
  const colsA = [], colsB = [];
  for (let j = 0; j < N; j++) {
    const ca = new Array(T), cb = new Array(T);
    for (let i = 0; i < T; i++) {
      ca[i] = sa.mat ? sa.data[i][j] : sa.data[0][i];
      cb[i] = sb.mat ? sb.data[i][j] : sb.data[0][i];
    }
    colsA.push(ca); colsB.push(cb);
  }
  const outs = [];
  for (let j = 0; j < N; j++) outs.push(fn(colsA[j], colsB[j]));
  const out = new Array(T);
  for (let i = 0; i < T; i++) {
    const row = new Array(N);
    for (let j = 0; j < N; j++) row[j] = outs[j][i];
    out[i] = row;
  }
  return out;
}
export function applyTS3(a, b, c, ctx, fn) {
  // implemented via broadcasting matrices; used by conditional rolling ops
  const sa = vecOrMat(a, ctx), sb = vecOrMat(b, ctx), sc = vecOrMat(c, ctx);
  if (sa.T !== sb.T || sa.T !== sc.T) throw new OplibError('E_SHAPE_MISMATCH', 'time length mismatch');
  const T = sa.T, mat = sa.mat || sb.mat || sc.mat;
  if (!mat) return fn(sa.data[0], sb.data[0], sc.data[0]);
  const N = [sa, sb, sc].find(s => s.mat).N;
  const outs = [];
  for (let j = 0; j < N; j++) {
    const xa = new Array(T), xb = new Array(T), xc = new Array(T);
    for (let i = 0; i < T; i++) {
      xa[i] = sa.mat ? sa.data[i][j] : sa.data[0][i];
      xb[i] = sb.mat ? sb.data[i][j] : sb.data[0][i];
      xc[i] = sc.mat ? sc.data[i][j] : sc.data[0][i];
    }
    outs.push(fn(xa, xb, xc));
  }
  const out = new Array(T);
  for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = outs[j][i]; out[i] = row; }
  return out;
}

// ---------- basic time evolution ----------
function delayVec(x, lag) {
  const T = x.length, out = new Array(T).fill(NaN);
  if (lag === 0) return x.slice();
  for (let i = lag; i < T; i++) out[i] = Number.isFinite(x[i - lag]) ? x[i - lag] : NaN;
  return out;
}
function diffVec(x, lag = 1) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = lag; i < T; i++) {
    if (Number.isFinite(x[i]) && Number.isFinite(x[i - lag])) out[i] = numOut(x[i] - x[i - lag]);
  }
  return out;
}
function pctChangeVec(x, lag = 1) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = lag; i < T; i++) {
    const prev = x[i - lag];
    if (Number.isFinite(x[i]) && Number.isFinite(prev) && prev !== 0) out[i] = numOut(x[i] / prev - 1);
  }
  return out;
}
function rollMeanVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) out[i] = meanOf(x, i - w + 1, i);
  return out;
}
function rollSumVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) out[i] = sumOf(x, i - w + 1, i);
  return out;
}
function rollStat(x, w, statFn) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) out[i] = numOut(statFn(i - w + 1, i));
  return out;
}
function emaVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  if (w <= 0) return out;
  const alpha = 2 / (w + 1);
  // strict: seed with SMA of first w finite values; any NaN before completion poisons output
  let seedSum = 0, seedOk = true, count = 0;
  for (let i = 0; i < Math.min(w, T); i++) {
    if (!Number.isFinite(x[i])) { seedOk = false; }
    seedSum += x[i]; count++;
  }
  if (T >= w && seedOk) {
    let prev = seedSum / w;
    out[w - 1] = numOut(prev);
    for (let i = w; i < T; i++) {
      if (!Number.isFinite(x[i])) break; // poisoned
      prev = alpha * x[i] + (1 - alpha) * prev;
      out[i] = numOut(prev);
    }
  }
  return out;
}
function emaSeedVec(x, alpha) {
  // seed at first finite value, strict NaN poison
  const T = x.length, out = new Array(T).fill(NaN);
  let prev = null;
  for (let i = 0; i < T; i++) {
    if (!Number.isFinite(x[i])) { if (prev !== null) break; continue; }
    if (prev === null) { prev = x[i]; out[i] = numOut(prev); }
    else { prev = alpha * x[i] + (1 - alpha) * prev; out[i] = numOut(prev); }
  }
  return out;
}
function wmaVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  const denom = w * (w + 1) / 2;
  for (let i = w - 1; i < T; i++) {
    let s = 0, ok = true, c = 0;
    for (let k = 0; k < w; k++) {
      const v = x[i - w + 1 + k];
      if (!Number.isFinite(v)) { ok = false; break; }
      const term = (k + 1) * v;
      const t = s + term;
      if (Math.abs(s) >= Math.abs(term)) c += (s - t) + term; else c += (term - t) + s;
      s = t;
    }
    out[i] = ok ? numOut((s + c) / denom) : NaN;
  }
  return out;
}
function slopeVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  const xs = new Array(w);
  for (let k = 0; k < w; k++) xs[k] = k;
  for (let i = w - 1; i < T; i++) {
    const y = x.slice(i - w + 1, i + 1);
    const r = olsRange(y, xs, 0, w - 1);
    out[i] = r ? numOut(r.slope) : NaN;
  }
  return out;
}
function r2Vec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  const xs = new Array(w); for (let k = 0; k < w; k++) xs[k] = k;
  for (let i = w - 1; i < T; i++) {
    const y = x.slice(i - w + 1, i + 1);
    const r = olsRange(y, xs, 0, w - 1);
    out[i] = r ? numOut(r.r2) : NaN;
  }
  return out;
}
function residVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  const xs = new Array(w); for (let k = 0; k < w; k++) xs[k] = k;
  for (let i = w - 1; i < T; i++) {
    const y = x.slice(i - w + 1, i + 1);
    const r = olsRange(y, xs, 0, w - 1);
    if (r) out[i] = numOut(y[w - 1] - (r.intercept + r.slope * (w - 1)));
  }
  return out;
}
function trendVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  const xs = new Array(w); for (let k = 0; k < w; k++) xs[k] = k;
  for (let i = w - 1; i < T; i++) {
    const y = x.slice(i - w + 1, i + 1);
    const r = olsRange(y, xs, 0, w - 1);
    if (r) out[i] = numOut(r.intercept + r.slope * (w - 1));
  }
  return out;
}

// ---------- HP filter (rolling, causal) ----------
function solvePenta(a, b, c, d, e, rhs) {
  // symmetric pentadiagonal A: diag a[i], first off b[i] (A[i][i+1]), second off c[i] (A[i][i+2])
  // lower L: d[i] (i,i-1), e[i] (i,i-2). Cholesky A = L L^T
  const n = rhs.length;
  const l0 = new Array(n).fill(0); // diag
  const l1 = new Array(n).fill(0); // sub1 (i,i-1)
  const l2 = new Array(n).fill(0); // sub2 (i,i-2)
  for (let i = 0; i < n; i++) {
    let v = a[i] - (i >= 1 ? l1[i] * l1[i] : 0) - (i >= 2 ? l2[i] * l2[i] : 0);
    if (!(v > 0)) return null;
    l0[i] = Math.sqrt(v);
    if (i + 1 < n) {
      l1[i + 1] = (b[i] - (i >= 1 ? l2[i + 1] * l1[i] : 0)) / l0[i]; // note l2[i+1] set later? careful
    }
    if (i + 2 < n) {
      l2[i + 2] = c[i] / l0[i];
    }
  }
  // The above ordering has a bug for l2[i+1]*l1[i] when l2[i+1] not computed yet.
  // Use a clean direct banded Cholesky below instead.
  return null;
}
function hpSolve(rhs, lambda) {
  // Dense-free elimination for pentadiagonal via standard LDL^T using known bands
  const n = rhs.length;
  if (n < 4) return null;
  // Build bands: diag (d0), upper1 (d1), upper2 (d2)
  const d0 = new Array(n).fill(1), d1 = new Array(n).fill(0), d2 = new Array(n).fill(0);
  for (let i = 0; i < n - 2; i++) {
    // second-diff row [1, -2, 1] at cols i,i+1,i+2 contributes to blocks
    const v = [1, -2, 1];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      const r = i + a, c = i + b;
      if (r === c) d0[r] += lambda * v[a] * v[b];
      else if (c === r + 1) d1[r] += lambda * v[a] * v[b];
      else if (c === r + 2) d2[r] += lambda * v[a] * v[b];
    }
  }
  // Cholesky L bands: l0 diag, l1 subdiag (i,i-1), l2 sub2 (i,i-2)
  const l0 = new Array(n), l1 = new Array(n).fill(0), l2 = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    if (i === 0) {
      l0[i] = Math.sqrt(d0[i]);
    } else if (i === 1) {
      l1[i] = d1[0] / l0[0];
      l0[i] = Math.sqrt(d0[i] - l1[i] * l1[i]);
    } else {
      l1[i] = (d1[i - 1] - l2[i] * 0) / l0[i - 1]; // placeholder, recompute properly below
      // correct formula: A[i][i-1] = l1[i]*l0[i-1] + l2[i]*l1[i-1]
      l2[i] = d2[i - 2] / l0[i - 2];
      l1[i] = (d1[i - 1] - l2[i] * l1[i - 1]) / l0[i - 1];
      const v = d0[i] - l1[i] * l1[i] - l2[i] * l2[i];
      if (!(v > 0)) return null;
      l0[i] = Math.sqrt(v);
    }
  }
  // forward L z = rhs
  const z = new Array(n);
  for (let i = 0; i < n; i++) {
    let s = rhs[i];
    if (i >= 1) s -= l1[i] * z[i - 1];
    if (i >= 2) s -= l2[i] * z[i - 2];
    z[i] = s / l0[i];
  }
  // backward L^T x = z
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = z[i];
    if (i + 1 < n) s -= l1[i + 1] * x[i + 1];
    if (i + 2 < n) s -= l2[i + 2] * x[i + 2];
    x[i] = s / l0[i];
  }
  return x;
}
function hpTrendVec(x, w, lambda) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) {
    const start = i - w + 1;
    if (!allFinite(x, start, i)) continue;
    const y = x.slice(start, i + 1);
    const sol = hpSolve(y, lambda);
    if (sol) out[i] = numOut(sol[w - 1]);
  }
  return out;
}

// ---------- calendar helpers ----------
function shiftMonthsISO(dateStr, months) {
  const [y, m, d] = dateStr.split('-').map(Number);
  const total = y * 12 + (m - 1) + months;
  const ny = Math.floor(total / 12);
  const nm = total - ny * 12;
  const lastDay = new Date(Date.UTC(ny, nm + 1, 0)).getUTCDate();
  const nd = Math.min(d, lastDay);
  return `${String(ny).padStart(4, '0')}-${String(nm + 1).padStart(2, '0')}-${String(nd).padStart(2, '0')}`;
}
function dateIndexMap(dates) {
  if (!Array.isArray(dates) || dates.length === 0) throw new OplibError('E_NEED_DATES', 'calendar operator requires ctx.dates');
  return dates;
}
function findLastIndexLE(dates, target) {
  let lo = 0, hi = dates.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (dates[mid] <= target) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}
function calLagVec(x, dates, months) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = 0; i < T; i++) {
    const target = shiftMonthsISO(dates[i], -months);
    const idx = findLastIndexLE(dates, target);
    if (idx >= 0 && Number.isFinite(x[idx])) out[i] = x[idx];
  }
  return out;
}

// ---------- HP / recursive helpers ----------
function kalmanLevelVec(x, q, r) {
  const T = x.length, out = new Array(T).fill(NaN);
  if (!(q >= 0) || !(r > 0)) throw new OplibError('E_BAD_ARG', 'kalman requires q>=0, r>0');
  let state = null, P = 0, poisoned = false;
  for (let i = 0; i < T; i++) {
    if (!Number.isFinite(x[i])) { if (state !== null) poisoned = true; continue; }
    if (poisoned) continue;
    if (state === null) { state = x[i]; P = 0; out[i] = state; continue; }
    const Ppred = P + q;
    const K = Ppred / (Ppred + r);
    state = state + K * (x[i] - state);
    P = (1 - K) * Ppred;
    out[i] = numOut(state);
  }
  return out;
}
function holtVec(x, alpha, beta) {
  const T = x.length, out = new Array(T).fill(NaN);
  if (!(alpha > 0 && alpha <= 1) || !(beta >= 0 && beta < 1)) throw new OplibError('E_BAD_ARG', 'holt requires 0<alpha<=1, 0<=beta<1');
  let L = null, Tr = null, idx = 0, firstVal = null, poisoned = false;
  const finiteIdx = [];
  for (let i = 0; i < T; i++) {
    if (!Number.isFinite(x[i])) { if (finiteIdx.length > 0) poisoned = true; continue; }
    if (poisoned) continue;
    finiteIdx.push(i);
  }
  if (finiteIdx.length === 0) return out;
  const i0 = finiteIdx[0];
  L = x[i0]; Tr = 0; out[i0] = numOut(L);
  if (finiteIdx.length >= 2) {
    const i1 = finiteIdx[1];
    // initialize trend from gap (assuming consecutive observations)
    Tr = (x[i1] - L) / (i1 - i0);
    const Lprev = L;
    L = alpha * x[i1] + (1 - alpha) * (Lprev + Tr * (i1 - i0));
    Tr = beta * (L - Lprev) / (i1 - i0) + (1 - beta) * Tr;
    out[i1] = numOut(L);
  }
  for (let k = 2; k < finiteIdx.length; k++) {
    const i = finiteIdx[k], ip = finiteIdx[k - 1];
    const dt = i - ip;
    const Lprev = L;
    L = alpha * x[i] + (1 - alpha) * (Lprev + Tr * dt);
    Tr = beta * (L - Lprev) / dt + (1 - beta) * Tr;
    out[i] = numOut(L);
  }
  return out;
}
function seasonalAdjustVec(x, period) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = period; i < T; i++) {
    const vals = [];
    for (let j = i - period; j >= 0; j -= period) if (Number.isFinite(x[j])) vals.push(x[j]);
    if (vals.length === 0 || !Number.isFinite(x[i])) continue;
    const s = vals.reduce((a, b) => a + b, 0) / vals.length;
    if (s !== 0) out[i] = numOut(x[i] / s - 1);
  }
  return out;
}
function streakVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  // requires w? capped by w on diff sequence; output count of consecutive diffs with same sign as latest diff (within last w diffs)
  for (let i = 1; i < T; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(x[i - 1])) continue;
    let dir = Math.sign(x[i] - x[i - 1]);
    if (dir === 0) { out[i] = 0; continue; }
    let cnt = 1;
    for (let k = 2; k <= Math.min(w, i); k++) {
      if (!Number.isFinite(x[i - k]) || !Number.isFinite(x[i - k + 1])) break;
      const d = Math.sign(x[i - k + 1] - x[i - k]);
      if (d === dir) cnt++; else break;
    }
    out[i] = dir * cnt;
  }
  return out;
}
function directionConsistencyVec(x, w) {
  // fraction of consecutive nonzero diffs that have same sign as previous nonzero diff, over last w diffs
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w; i < T; i++) { // need w+1 points => w diffs
    let ok = true, same = 0, pairs = 0, prevSign = null;
    for (let k = i - w + 1; k <= i; k++) {
      if (!Number.isFinite(x[k]) || !Number.isFinite(x[k - 1])) { ok = false; break; }
      const d = Math.sign(x[k] - x[k - 1]);
      if (d === 0) continue;
      if (prevSign !== null) { pairs++; if (d === prevSign) same++; }
      prevSign = d;
    }
    if (ok) out[i] = pairs > 0 ? same / pairs : NaN;
  }
  return out;
}
function upRatioVec(x, w) {
  const T = x.length, out = new Array(T).fill(NaN);
  for (let i = w; i < T; i++) {
    let up = 0, down = 0, ok = true, nz = 0;
    for (let k = i - w + 1; k <= i; k++) {
      if (!Number.isFinite(x[k]) || !Number.isFinite(x[k - 1])) { ok = false; break; }
      const d = x[k] - x[k - 1];
      if (d > 0) { up++; nz++; } else if (d < 0) { down++; nz++; }
    }
    if (ok) out[i] = nz > 0 ? up / nz : 0.5; // no nonzero moves -> neutral 0.5
  }
  return out;
}
function rankCorrVec(a, b, w) {
  const T = a.length, out = new Array(T).fill(NaN);
  for (let i = w - 1; i < T; i++) {
    const start = i - w + 1;
    if (!allFinite(a, start, i) || !allFinite(b, start, i)) continue;
    const ra = averageRanks(a, start, i), rb = averageRanks(b, start, i);
    out[i] = corrOf(ra, rb, 0, w - 1);
  }
  return out;
}
function averageRanks(x, start, end) {
  const n = end - start + 1;
  const idx = new Array(n);
  for (let k = 0; k < n; k++) idx[k] = k;
  idx.sort((p, q) => x[start + p] - x[start + q]);
  const ranks = new Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && x[start + idx[j + 1]] === x[start + idx[i]]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[idx[k]] = avg;
    i = j + 1;
  }
  return ranks;
}

// ---------- operator table ----------
export const timeseriesOps = {
  delay: { fn: (x, n, ctx) => { assertWindow(n, 'lag', 0); return applyTS1(x, ctx, v => delayVec(v, n)); } },
  diff: { fn: (x, lag, ctx) => { if (lag === undefined) lag = 1; { assertWindow(lag, 'lag', 1); return applyTS1(x, ctx, v => diffVec(v, lag)); } } },
  pct_change: { fn: (x, lag, ctx) => { if (lag === undefined) lag = 1; { assertWindow(lag, 'lag', 1); return applyTS1(x, ctx, v => pctChangeVec(v, lag)); } } },
  returns: { fn: (x, ctx) => applyTS1(x, ctx, v => pctChangeVec(v, 1)) },
  roc: { fn: (x, lag, ctx) => { if (lag === undefined) lag = 1; { assertWindow(lag, 'lag', 1); return applyTS1(x, ctx, v => pctChangeVec(v, lag)); } } },
  diff2: { fn: (x, lag, ctx) => { if (lag === undefined) lag = 1; { assertWindow(lag, 'lag', 1); return applyTS1(x, ctx, v => diffVec(diffVec(v, lag), lag)); } } },
  yoy: { fn: (x, lag, ctx) => { if (lag === undefined) lag = 12; { assertWindow(lag, 'lag', 1); return applyTS1(x, ctx, v => pctChangeVec(v, lag)); } } },
  yoy_of_yoy: { fn: (x, lag, ctx) => { if (lag === undefined) lag = 12; { assertWindow(lag, 'lag', 1); return applyTS1(x, ctx, v => pctChangeVec(pctChangeVec(v, lag), lag)); } } },
  cagr: { fn: (x, w, ctx, ppy = 252) => {
    assertWindow(w, 'w', 2);
    if (!(ppy > 0)) throw new OplibError('E_BAD_ARG', 'ppy must be >0');
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w; i < T; i++) {
        const a = v[i - w], b = v[i];
        if (Number.isFinite(a) && Number.isFinite(b) && a > 0 && b > 0) out[i] = numOut(Math.pow(b / a, ppy / w) - 1);
      }
      return out;
    });
  } },
  total_return: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => pctChangeVec(v, w)); } },
  sma: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => rollMeanVec(v, w)); } },
  ts_mean: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => rollMeanVec(v, w)); } },
  ts_sum: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => rollSumVec(v, w)); } },
  ts_std: { fn: (x, w, ctx, ddof = 1) => {
    assertWindow(w, 'w', 2); if (ddof !== 0 && ddof !== 1) throw new OplibError('E_BAD_ARG', 'ddof must be 0 or 1');
    return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => { const q = varianceOf(v, s, e, ddof); return q >= 0 ? Math.sqrt(q) : NaN; }));
  } },
  ts_variance: { fn: (x, w, ctx, ddof = 1) => {
    assertWindow(w, 'w', 2); if (ddof !== 0 && ddof !== 1) throw new OplibError('E_BAD_ARG', 'ddof must be 0 or 1');
    return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => varianceOf(v, s, e, ddof)));
  } },
  ts_median: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => medianOf(v, s, e))); } },
  ts_min: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let m = Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } m = Math.min(m, v[k]); } if (ok) o[i] = m; } return o; }); } },
  ts_max: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let m = -Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } m = Math.max(m, v[k]); } if (ok) o[i] = m; } return o; }); } },
  ts_range: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mn = Infinity, mx = -Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mn = Math.min(mn, v[k]); mx = Math.max(mx, v[k]); } if (ok) o[i] = mx - mn; } return o; }); } },
  ts_mad: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => medianAbsDevOf(v, s, e))); } },
  ts_mean_abs_dev: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => madAboutMean(v, s, e))); } },
  ts_quantile: { fn: (x, w, q, ctx) => {
    assertWindow(w, 'w', 1); if (typeof q !== 'number' || !(q >= 0 && q <= 1)) throw new OplibError('E_BAD_ARG', 'q must be in [0,1]');
    return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => quantileOf(v, s, e, q)));
  } },
  ts_rank: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const cur = v[i]; if (!Number.isFinite(cur)) continue;
        let less = 0, eq = 0, ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (!Number.isFinite(v[k])) { ok = false; break; }
          if (v[k] < cur) less++; else if (v[k] === cur) eq++;
        }
        if (ok) out[i] = (less + 0.5 * eq) / w;
      }
      return out;
    });
  } },
  ts_percentile: { fn: (x, w, ctx) => timeseriesOps.ts_rank.fn(x, w, ctx) },
  ts_zscore: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1, e = i;
        const m = meanOf(v, s, e); const va = varianceOf(v, s, e, 1);
        if (Number.isFinite(m) && va > 0 && Number.isFinite(v[i])) out[i] = numOut((v[i] - m) / Math.sqrt(va));
      }
      return out;
    });
  } },
  ts_robust_z: { fn: (x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS1(x, ctx, v => {
      const T = v.length, out = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1, e = i;
        const med = medianOf(v, s, e); const mad = medianAbsDevOf(v, s, e);
        if (Number.isFinite(med) && mad > 0 && Number.isFinite(v[i])) out[i] = numOut((v[i] - med) / (1.4826 * mad));
      }
      return out;
    });
  } },
  ts_deviation: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const m = rollMeanVec(v, w); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(m[i]) ? numOut(val - m[i]) : NaN)); }); } },
  ts_deviation_pct: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const m = rollMeanVec(v, w); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(m[i]) && m[i] !== 0 ? numOut(val / m[i] - 1) : NaN)); }); } },
  ts_drawdown: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mx = -Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mx = Math.max(mx, v[k]); } if (ok && mx !== 0) o[i] = numOut(v[i] / mx - 1); } return o; }); } },
  ts_max_drawdown: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let peak = -Infinity, mdd = 0, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k]) || v[k] <= 0) { ok = false; break; } peak = Math.max(peak, v[k]); mdd = Math.min(mdd, v[k] / peak - 1); } if (ok) o[i] = numOut(mdd); } return o; }); } },
  ts_range_position: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mn = Infinity, mx = -Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mn = Math.min(mn, v[k]); mx = Math.max(mx, v[k]); } if (ok) o[i] = mx === mn ? 0.5 : numOut((v[i] - mn) / (mx - mn)); } return o; }); } },
  ts_dist_high_pct: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mx = -Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mx = Math.max(mx, v[k]); } if (ok && mx !== 0) o[i] = numOut(v[i] / mx - 1); } return o; }); } },
  ts_dist_low_pct: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mn = Infinity, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } mn = Math.min(mn, v[k]); } if (ok && mn !== 0) o[i] = numOut(v[i] / mn - 1); } return o; }); } },
  ts_time_since_high: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mx = -Infinity, idx = -1, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] > mx) { mx = v[k]; idx = k; } } if (ok) o[i] = i - idx; } return o; }); } },
  ts_time_since_low: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let mn = Infinity, idx = -1, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] < mn) { mn = v[k]; idx = k; } } if (ok) o[i] = i - idx; } return o; }); } },
  ts_slope: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => slopeVec(v, w)); } },
  ts_r2: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => r2Vec(v, w)); } },
  ts_slope_pct: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => { const sl = slopeVec(v, w), m = rollMeanVec(v, w); return sl.map((s, i) => (Number.isFinite(s) && Number.isFinite(m[i]) && m[i] !== 0 ? numOut(s * (w - 1) / m[i]) : NaN)); }); } },
  ts_trend: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => trendVec(v, w)); } },
  ts_cycle: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => { const tr = trendVec(v, w); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(tr[i]) ? numOut(val - tr[i]) : NaN)); }); } },
  ts_residual: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => residVec(v, w)); } },
  ema: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => emaVec(v, w)); } },
  ema_halflife: { fn: (x, h, ctx) => {
    if (typeof h !== 'number' || !(h > 0)) throw new OplibError('E_BAD_ARG', 'half-life must be >0');
    const alpha = 1 - Math.pow(2, -1 / h);
    return applyTS1(x, ctx, v => emaSeedVec(v, alpha));
  } },
  wma: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => wmaVec(v, w)); } },
  ewma: { fn: (x, alpha, ctx) => {
    if (!(alpha > 0 && alpha <= 1)) throw new OplibError('E_BAD_ARG', 'alpha must be (0,1]');
    return applyTS1(x, ctx, v => emaSeedVec(v, alpha));
  } },
  ma_diff: { fn: (x, fast, slow, ctx) => { assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1); return applyTS2(x, x, ctx, (v) => { const a = rollMeanVec(v, fast), b = rollMeanVec(v, slow); return a.map((u, i) => (Number.isFinite(u) && Number.isFinite(b[i]) ? numOut(u - b[i]) : NaN)); }); } },
  ma_ratio: { fn: (x, fast, slow, ctx) => { assertWindow(fast, 'fast', 1); assertWindow(slow, 'slow', 1); return applyTS1(x, ctx, v => { const a = rollMeanVec(v, fast), b = rollMeanVec(v, slow); return a.map((u, i) => (Number.isFinite(u) && Number.isFinite(b[i]) && b[i] !== 0 ? numOut(u / b[i]) : NaN)); }); } },
  ts_highpass: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const m = rollMeanVec(v, w); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(m[i]) ? numOut(val - m[i]) : NaN)); }); } },
  ts_lowpass: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => rollMeanVec(v, w)); } },
  ts_streak: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => streakVec(v, w)); } },
  ts_run_length: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => streakVec(v, w)); } },
  ts_direction_consistency: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => directionConsistencyVec(v, w)); } },
  ts_up_ratio: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => upRatioVec(v, w)); } },
  ts_down_ratio: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const u = upRatioVec(v, w); return u.map(val => (Number.isFinite(val) ? numOut(1 - val) : NaN)); }); } },
  ts_win_rate: { fn: (x, w, ctx) => { assertWindow(w, 'w', 1); return applyTS1(x, ctx, v => { const o = new Array(v.length).fill(NaN); for (let i = w - 1; i < v.length; i++) { let c = 0, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] > 0) c++; } if (ok) o[i] = c / w; } return o; }); } },
  ts_autocorr: { fn: (x, w, lag, ctx) => {
    assertWindow(w, 'w', 3); assertWindow(lag, 'lag', 1); if (lag >= w) throw new OplibError('E_BAD_ARG', 'lag must be < w');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const start = i - w + 1;
        const a = [], b = [];
        for (let k = start + lag; k <= i; k++) { if (!Number.isFinite(v[k]) || !Number.isFinite(v[k - lag])) { a.length = 0; break; } a.push(v[k]); b.push(v[k - lag]); }
        if (a.length >= 2) o[i] = corrOf(a, b, 0, a.length - 1);
      }
      return o;
    });
  } },
  rolling_corr: { fn: (a, b, w, ctx) => { assertWindow(w, 'w', 2); return applyTS2(a, b, ctx, (x, y) => { const o = new Array(x.length).fill(NaN); for (let i = w - 1; i < x.length; i++) o[i] = corrOf(x, y, i - w + 1, i); return o; }); } },
  rolling_cov: { fn: (a, b, w, ctx, ddof = 1) => { assertWindow(w, 'w', 2); return applyTS2(a, b, ctx, (x, y) => { const o = new Array(x.length).fill(NaN); for (let i = w - 1; i < x.length; i++) o[i] = covarianceOf(x, y, i - w + 1, i, ddof); return o; }); } },
  rolling_beta: { fn: (y, x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS2(y, x, ctx, (yv, xv) => {
      const o = new Array(yv.length).fill(NaN);
      for (let i = w - 1; i < yv.length; i++) {
        const s = i - w + 1;
        const xs = [], ys = [];
        for (let k = s; k <= i; k++) { xs.push(xv[k]); ys.push(yv[k]); }
        const r = olsRange(ys, xs, 0, w - 1);
        if (r) o[i] = numOut(r.slope);
      }
      return o;
    });
  } },
  rolling_alpha: { fn: (y, x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS2(y, x, ctx, (yv, xv) => {
      const o = new Array(yv.length).fill(NaN);
      for (let i = w - 1; i < yv.length; i++) {
        const s = i - w + 1;
        const xs = [], ys = [];
        for (let k = s; k <= i; k++) { xs.push(xv[k]); ys.push(yv[k]); }
        const r = olsRange(ys, xs, 0, w - 1);
        if (r) o[i] = numOut(r.intercept);
      }
      return o;
    });
  } },
  rolling_resid: { fn: (y, x, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS2(y, x, ctx, (yv, xv) => {
      const o = new Array(yv.length).fill(NaN);
      for (let i = w - 1; i < yv.length; i++) {
        const s = i - w + 1;
        const xs = [], ys = [];
        for (let k = s; k <= i; k++) { xs.push(xv[k]); ys.push(yv[k]); }
        const r = olsRange(ys, xs, 0, w - 1);
        if (r) o[i] = numOut(yv[i] - (r.intercept + r.slope * xv[i]));
      }
      return o;
    });
  } },
  rolling_rank_corr: { fn: (a, b, w, ctx) => { assertWindow(w, 'w', 3); return applyTS2(a, b, ctx, (x, y) => rankCorrVec(x, y, w)); } },
  corr_change: { fn: (a, b, w, ctx) => {
    assertWindow(w, 'w', 2);
    return applyTS2(a, b, ctx, (x, y) => {
      const c = new Array(x.length).fill(NaN);
      for (let i = w - 1; i < x.length; i++) c[i] = corrOf(x, y, i - w + 1, i);
      const o = new Array(x.length).fill(NaN);
      for (let i = 2 * w - 1; i < x.length; i++) if (Number.isFinite(c[i]) && Number.isFinite(c[i - w])) o[i] = numOut(c[i] - c[i - w]);
      return o;
    });
  } },
  conditional_corr: { fn: (a, b, cond, w, ctx) => {
    assertWindow(w, 'w', 2);
    const sa = vecOrMat(a, ctx), sb = vecOrMat(b, ctx), sc = vecOrMat(cond, ctx);
    if (sa.T !== sb.T || sa.T !== sc.T) throw new OplibError('E_SHAPE_MISMATCH', 'time length mismatch');
    const T = sa.T, mat = sa.mat || sb.mat || sc.mat, N = mat ? [sa, sb, sc].find(s => s.mat).N : 1;
    const cols = (s) => Array.from({ length: N }, (_, j) => Array.from({ length: T }, (_, i) => s.mat ? s.data[i][j] : s.data[0][i]));
    const ca = cols(sa), cb = cols(sb), cc = cols(sc);
    const outs = [];
    for (let j = 0; j < N; j++) {
      const o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const av = [], bv = [];
        let ok = true;
        for (let k = i - w + 1; k <= i; k++) {
          if (!Number.isFinite(ca[j][k]) || !Number.isFinite(cb[j][k]) || !Number.isFinite(cc[j][k])) { ok = false; break; }
          if (cc[j][k] > 0) { av.push(ca[j][k]); bv.push(cb[j][k]); }
        }
        if (ok && av.length >= 2) o[i] = corrOf(av, bv, 0, av.length - 1);
      }
      outs.push(o);
    }
    if (!mat) return outs[0];
    const out = new Array(T); for (let i = 0; i < T; i++) { const row = new Array(N); for (let j = 0; j < N; j++) row[j] = outs[j][i]; out[i] = row; } return out;
  } },
  lead_lag_best_lag: { fn: (a, b, w, maxLag, ctx) => {
    assertWindow(w, 'w', 3); assertWindow(maxLag, 'maxLag', 1); if (maxLag >= w) throw new OplibError('E_BAD_ARG', 'maxLag must be < w');
    // y_t = a_t; x lagged: b_{t-k}; returns k in [-maxLag, maxLag] maximizing |corr| over trailing window (requires w+maxLag points)
    return applyTS2(a, b, ctx, (x, y) => {
      const T = x.length, o = new Array(T).fill(NaN);
      for (let i = w - 1 + maxLag; i < T; i++) {
        let bestK = null, bestAbs = -1;
        for (let k = -maxLag; k <= maxLag; k++) {
          const av = [], bv = [];
          for (let t = i - w + 1; t <= i; t++) {
            const tt = t - k;
            if (tt < 0 || tt >= T) { av.length = 0; break; }
            if (!Number.isFinite(x[t]) || !Number.isFinite(y[tt])) { av.length = 0; break; }
            av.push(x[t]); bv.push(y[tt]);
          }
          if (av.length < 2) continue;
          const r = corrOf(av, bv, 0, av.length - 1);
          if (Number.isFinite(r) && Math.abs(r) > bestAbs) { bestAbs = Math.abs(r); bestK = k; }
        }
        if (bestK !== null) o[i] = bestK;
      }
      return o;
    });
  } },
  lead_lag_best_corr: { fn: (a, b, w, maxLag, ctx) => {
    assertWindow(w, 'w', 3); assertWindow(maxLag, 'maxLag', 1); if (maxLag >= w) throw new OplibError('E_BAD_ARG', 'maxLag must be < w');
    return applyTS2(a, b, ctx, (x, y) => {
      const T = x.length, o = new Array(T).fill(NaN);
      for (let i = w - 1 + maxLag; i < T; i++) {
        let best = null, bestAbs = -1;
        for (let k = -maxLag; k <= maxLag; k++) {
          const av = [], bv = [];
          for (let t = i - w + 1; t <= i; t++) {
            const tt = t - k;
            if (tt < 0 || tt >= T) { av.length = 0; break; }
            if (!Number.isFinite(x[t]) || !Number.isFinite(y[tt])) { av.length = 0; break; }
            av.push(x[t]); bv.push(y[tt]);
          }
          if (av.length < 2) continue;
          const r = corrOf(av, bv, 0, av.length - 1);
          if (Number.isFinite(r) && Math.abs(r) > bestAbs) { bestAbs = Math.abs(r); best = r; }
        }
        if (best !== null) o[i] = numOut(best);
      }
      return o;
    });
  } },
  // ---- calendar-aware ----
  cal_lag: { fn: (x, months, ctx) => {
    if (!Number.isInteger(months) || months < 1) throw new OplibError('E_BAD_ARG', 'months must be integer >=1');
    const dates = dateIndexMap(ctx.dates);
    return applyTS1(x, ctx, v => calLagVec(v, dates, months));
  } },
  cal_diff: { fn: (x, months, ctx) => {
    if (!Number.isInteger(months) || months < 1) throw new OplibError('E_BAD_ARG', 'months must be integer >=1');
    const dates = dateIndexMap(ctx.dates);
    return applyTS1(x, ctx, v => { const l = calLagVec(v, dates, months); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(l[i]) ? numOut(val - l[i]) : NaN)); });
  } },
  cal_pct_change: { fn: (x, months, ctx) => {
    if (!Number.isInteger(months) || months < 1) throw new OplibError('E_BAD_ARG', 'months must be integer >=1');
    const dates = dateIndexMap(ctx.dates);
    return applyTS1(x, ctx, v => { const l = calLagVec(v, dates, months); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(l[i]) && l[i] !== 0 ? numOut(val / l[i] - 1) : NaN)); });
  } },
  cal_yoy: { fn: (x, months, ctx) => { if (months !== 12) throw new OplibError('E_BAD_ARG', 'cal_yoy is fixed at 12 months'); return timeseriesOps.cal_pct_change.fn(x, months, ctx); } },
  // ---- decomposition / filters ----
  ts_hp_trend: { fn: (x, w, lambda, ctx) => { assertWindow(w, 'w', 4); if (!(lambda >= 0)) throw new OplibError('E_BAD_ARG', 'lambda must be >=0'); return applyTS1(x, ctx, v => hpTrendVec(v, w, lambda)); } },
  ts_hp_cycle: { fn: (x, w, lambda, ctx) => { assertWindow(w, 'w', 4); if (!(lambda >= 0)) throw new OplibError('E_BAD_ARG', 'lambda must be >=0'); return applyTS1(x, ctx, v => { const tr = hpTrendVec(v, w, lambda); return v.map((val, i) => (Number.isFinite(val) && Number.isFinite(tr[i]) ? numOut(val - tr[i]) : NaN)); }); } },
  ts_seasonal_adjust: { fn: (x, period, ctx) => { assertWindow(period, 'period', 2); return applyTS1(x, ctx, v => seasonalAdjustVec(v, period)); } },
  ts_kalman: { fn: (x, q, r, ctx) => { if (typeof q !== 'number' || typeof r !== 'number') throw new OplibError('E_BAD_ARG', 'q,r must be numbers'); return applyTS1(x, ctx, v => kalmanLevelVec(v, q, r)); } },
  ts_holt: { fn: (x, alpha, beta, ctx) => { if (typeof alpha !== 'number' || typeof beta !== 'number') throw new OplibError('E_BAD_ARG', 'alpha,beta must be numbers'); return applyTS1(x, ctx, v => holtVec(v, alpha, beta)); } },
  // ---- risk/stat extras ----
  ts_skew: { fn: (x, w, ctx) => { assertWindow(w, 'w', 3); return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => skewOf(v, s, e))); } },
  ts_kurt: { fn: (x, w, ctx) => { assertWindow(w, 'w', 4); return applyTS1(x, ctx, v => rollStat(v, w, (s, e) => kurtOf(v, s, e))); } },
  ts_cvar: { fn: (x, w, alpha, ctx) => {
    assertWindow(w, 'w', 2); if (!(alpha > 0 && alpha <= 1)) throw new OplibError('E_BAD_ARG', 'alpha must be (0,1]');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const arr = [];
        let ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } arr.push(v[k]); }
        if (!ok) continue;
        arr.sort((a, b) => a - b);
        const kk = Math.max(1, Math.floor(alpha * w));
        let s = 0; for (let j = 0; j < kk; j++) s += arr[j];
        o[i] = numOut(s / kk);
      }
      return o;
    });
  } },
  ts_hist_var: { fn: (x, w, alpha, ctx) => {
    assertWindow(w, 'w', 2); if (!(alpha > 0 && alpha <= 1)) throw new OplibError('E_BAD_ARG', 'alpha must be (0,1]');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const arr = [];
        let ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } arr.push(v[k]); }
        if (!ok) continue;
        arr.sort((a, b) => a - b);
        // lower alpha quantile (loss quantile)
        o[i] = numOut(quantileSorted(arr, alpha));
      }
      return o;
    });
  } },
  ts_tail_contrib: { fn: (x, w, q, ctx) => {
    assertWindow(w, 'w', 2); if (!(q > 0 && q < 1)) throw new OplibError('E_BAD_ARG', 'q must be in (0,1)');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const arr = [];
        let ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } arr.push(v[k]); }
        if (!ok) continue;
        const abs = arr.map(Math.abs);
        const total = abs.reduce((a, b) => a + b, 0);
        if (total === 0) { o[i] = NaN; continue; }
        const sorted = abs.slice().sort((a, b) => b - a);
        const kk = Math.max(1, Math.floor(q * w));
        let s = 0; for (let j = 0; j < kk; j++) s += sorted[j];
        o[i] = numOut(s / total);
      }
      return o;
    });
  } },
  ts_jump_fraction: { fn: (x, w, z, ctx) => {
    assertWindow(w, 'w', 3); if (!(z >= 0)) throw new OplibError('E_BAD_ARG', 'z must be >=0');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1;
        const m = meanOf(v, s, i), va = varianceOf(v, s, i, 1);
        if (!Number.isFinite(m) || !(va >= 0)) continue;
        const sd = Math.sqrt(va);
        let cnt = 0, ok = true;
        for (let k = s; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (sd === 0 ? v[k] !== m : Math.abs(v[k] - m) > z * sd) cnt++; }
        if (ok) o[i] = cnt / w;
      }
      return o;
    });
  } },
  ts_upside_std: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { const s = i - w + 1; let ss = 0, ok = true; for (let k = s; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } const d = Math.max(v[k], 0); ss += d * d; } if (ok) o[i] = Math.sqrt(ss / w); } return o; }); } },
  ts_downside_std: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { const s = i - w + 1; let ss = 0, ok = true; for (let k = s; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } const d = Math.min(v[k], 0); ss += d * d; } if (ok) o[i] = Math.sqrt(ss / w); } return o; }); } },
  ts_cv: { fn: (x, w, ctx) => { assertWindow(w, 'w', 2); return applyTS1(x, ctx, v => { const T = v.length, o = new Array(T).fill(NaN); for (let i = w - 1; i < T; i++) { const s = i - w + 1; const m = meanOf(v, s, i), va = varianceOf(v, s, i, 1); if (Number.isFinite(m) && va >= 0 && m !== 0) o[i] = numOut(Math.sqrt(va) / Math.abs(m)); } return o; }); } },
  ts_vol_of_vol: { fn: (x, w1, w2, ctx) => {
    assertWindow(w1, 'w1', 2); assertWindow(w2, 'w2', 2);
    return applyTS1(x, ctx, v => {
      const T = v.length;
      const vol = new Array(T).fill(NaN);
      for (let i = w1 - 1; i < T; i++) { const va = varianceOf(v, i - w1 + 1, i, 1); if (va >= 0) vol[i] = Math.sqrt(va); }
      const o = new Array(T).fill(NaN);
      for (let i = w1 + w2 - 2; i < T; i++) { const va = varianceOf(vol, i - w2 + 1, i, 1); if (va >= 0) o[i] = Math.sqrt(va); }
      return o;
    });
  } },
  ts_mean_if: { fn: (x, cond, w, ctx) => {
    assertWindow(w, 'w', 1);
    // trailing window of length w; mean of x where cond true; require at least 1 such obs; strict NaN in window? Missing x/cond -> NaN if either NaN in window
    return applyTS3(x, cond, cond, ctx, (xv, cv) => {
      const T = xv.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let s = 0, cnt = 0, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(xv[k]) || !Number.isFinite(cv[k])) { ok = false; break; } if (cv[k] !== 0) { s += xv[k]; cnt++; } }
        if (ok && cnt > 0) o[i] = numOut(s / cnt);
      }
      return o;
    });
  } },
  ts_sum_if: { fn: (x, cond, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS3(x, cond, cond, ctx, (xv, cv) => {
      const T = xv.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        let s = 0, cnt = 0, ok = true;
        for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(xv[k]) || !Number.isFinite(cv[k])) { ok = false; break; } if (cv[k] !== 0) { s += xv[k]; cnt++; } }
        if (ok) o[i] = cnt > 0 ? numOut(s) : 0;
      }
      return o;
    });
  } },
  ts_count_if: { fn: (cond, w, ctx) => {
    assertWindow(w, 'w', 1);
    return applyTS1(cond, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) { let c = 0, ok = true; for (let k = i - w + 1; k <= i; k++) { if (!Number.isFinite(v[k])) { ok = false; break; } if (v[k] !== 0) c++; } if (ok) o[i] = c; }
      return o;
    });
  } },
  ts_bin: { fn: (x, w, k, ctx) => {
    assertWindow(w, 'w', 2); if (!Number.isInteger(k) || k < 2) throw new OplibError('E_BAD_ARG', 'k must be integer >=2');
    return applyTS1(x, ctx, v => {
      const T = v.length, o = new Array(T).fill(NaN);
      for (let i = w - 1; i < T; i++) {
        const s = i - w + 1;
        if (!Number.isFinite(v[i])) continue;
        const sorted = [];
        let ok = true;
        for (let j = s; j <= i; j++) { if (!Number.isFinite(v[j])) { ok = false; break; } sorted.push(v[j]); }
        if (!ok) continue;
        sorted.sort((a, b) => a - b);
        let bin = 0;
        for (let j = 1; j < k; j++) { const th = quantileSorted(sorted, j / k); if (v[i] > th) bin = j; }
        o[i] = bin;
      }
      return o;
    });
  } },
};
