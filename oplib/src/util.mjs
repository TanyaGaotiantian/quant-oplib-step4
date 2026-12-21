import { OplibError } from './errors.mjs';

export const isNum = (v) => typeof v === 'number';
export const isScalar = (v) => typeof v === 'number';
export function isVector(v) { return Array.isArray(v) && (v.length === 0 || typeof v[0] === 'number'); }
export function isMatrix(v) { return Array.isArray(v) && (v.length === 0 || Array.isArray(v[0])); }

export function assertFiniteInput(v, name = 'input') {
  if (typeof v === 'number') {
    if (Number.isNaN(v)) return; // NaN = missing
    if (!Number.isFinite(v)) throw new OplibError('E_NONFINITE_INPUT', `${name} contains non-finite value: ${v}`);
    return;
  }
  if (Array.isArray(v)) {
    for (const x of v) {
      if (Array.isArray(x)) { for (const y of x) { if (typeof y === 'number' && !Number.isNaN(y) && !Number.isFinite(y)) throw new OplibError('E_NONFINITE_INPUT', `${name} contains non-finite value: ${y}`); } }
      else if (typeof x === 'number' && !Number.isNaN(x) && !Number.isFinite(x)) throw new OplibError('E_NONFINITE_INPUT', `${name} contains non-finite value: ${x}`);
    }
    return;
  }
  throw new OplibError('E_BAD_VALUE', `${name} is not a number/array`);
}

export function shapeOf(v) {
  if (typeof v === 'number') return { rank: 0, T: 1, N: 1 };
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'value is neither scalar nor array');
  if (v.length === 0) return { rank: 1, T: 0, N: 1 };
  if (Array.isArray(v[0])) return { rank: 2, T: v.length, N: v[0].length };
  return { rank: 1, T: v.length, N: 1 };
}

export function mapUnary(v, fn) {
  if (typeof v === 'number') return numOut(fn(v));
  if (!Array.isArray(v)) throw new OplibError('E_BAD_SHAPE', 'bad unary input');
  if (v.length && Array.isArray(v[0])) return v.map(row => row.map(x => numOut(fn(x))));
  return v.map(x => numOut(fn(x)));
}
export function mapBinary(a, b, fn) {
  if (typeof a === 'number' && typeof b === 'number') return numOut(fn(a, b));
  if (typeof a === 'number') {
    if (Array.isArray(b) && b.length && Array.isArray(b[0])) return b.map(row => row.map(x => numOut(fn(a, x))));
    return b.map(x => numOut(fn(a, x)));
  }
  if (typeof b === 'number') {
    if (Array.isArray(a) && a.length && Array.isArray(a[0])) return a.map(row => row.map(x => numOut(fn(x, b))));
    return a.map(x => numOut(fn(x, b)));
  }
  // both arrays
  const am = Array.isArray(a[0]);
  const bm = Array.isArray(b[0]);
  if (am && bm) {
    if (a.length !== b.length) throw new OplibError('E_SHAPE_MISMATCH', `matrix time length mismatch ${a.length} vs ${b.length}`);
    return a.map((row, i) => {
      const rb = b[i];
      if (rb.length !== row.length) throw new OplibError('E_SHAPE_MISMATCH', `matrix entity length mismatch`);
      return row.map((x, j) => numOut(fn(x, rb[j])));
    });
  }
  if (am && !bm) {
    if (a.length !== b.length) throw new OplibError('E_SHAPE_MISMATCH', `time length mismatch ${a.length} vs ${b.length}`);
    return a.map((row, i) => row.map(x => numOut(fn(x, b[i]))));
  }
  if (!am && bm) {
    if (a.length !== b.length) throw new OplibError('E_SHAPE_MISMATCH', `time length mismatch ${a.length} vs ${b.length}`);
    return b.map((row, i) => row.map(y => numOut(fn(a[i], y))));
  }
  if (a.length !== b.length) throw new OplibError('E_SHAPE_MISMATCH', `vector length mismatch ${a.length} vs ${b.length}`);
  return a.map((x, i) => numOut(fn(x, b[i])));
}
export function mapTernary(a, b, c, fn) {
  // fast path for scalar/1D via pairwise folding not valid; implement recursive broadcast
  const shapes = [a, b, c];
  const rank = Math.max(...shapes.map(s => shapeOf(s).rank));
  if (rank === 0) return numOut(fn(a, b, c));
  if (rank === 1) {
    const T = shapes.find(s => shapeOf(s).T > 1 || shapeOf(s).rank === 1)?.length ?? 1;
    for (const s of shapes) if (Array.isArray(s) && s.length !== T) throw new OplibError('E_SHAPE_MISMATCH', 'ternary vector length mismatch');
    const out = new Array(T);
    for (let i = 0; i < T; i++) out[i] = numOut(fn(valAt(a, i), valAt(b, i), valAt(c, i)));
    return out;
  }
  // rank 2: find matrix shape
  const mat = shapes.find(s => isMatrix(s));
  if (!mat) throw new OplibError('E_BAD_SHAPE', 'ternary rank error');
  const T = mat.length, N = mat[0].length;
  const out = new Array(T);
  for (let i = 0; i < T; i++) {
    const row = new Array(N);
    for (let j = 0; j < N; j++) row[j] = numOut(fn(valAt(a, i, j, T), valAt(b, i, j, T), valAt(c, i, j, T)));
    out[i] = row;
  }
  return out;
}
function valAt(v, i, j, T) {
  if (typeof v === 'number') return v;
  if (Array.isArray(v[0])) return v[i][j];
  return v.length === T || j === undefined ? v[i] : v[i];
}
export function numOut(x) {
  if (typeof x !== 'number') return NaN;
  if (Number.isNaN(x)) return NaN;
  if (!Number.isFinite(x)) return NaN; // Inf/-Inf never leave the engine
  return x;
}
export function assertWindow(w, name = 'window', min = 2) {
  if (!Number.isInteger(w) || w < min) throw new OplibError('E_BAD_WINDOW', `${name} must be an integer >= ${min}, got ${w}`);
  return w;
}
export function assertScalar(x, name = 'arg') {
  if (typeof x !== 'number' || Number.isNaN(x)) throw new OplibError('E_BAD_ARG', `${name} must be a finite scalar, got ${x}`);
  return x;
}
export function zeros(n) { return new Array(n).fill(NaN); }
export function allFiniteWindow(arr, start, end) {
  for (let i = start; i <= end; i++) { const v = arr[i]; if (!(typeof v === 'number') || Number.isNaN(v)) return false; }
  return true;
}
export function getSeriesArg(v, T, name = 'series') {
  if (typeof v === 'number') return new Array(T).fill(v);
  if (Array.isArray(v) && v.length === T && (v.length === 0 || typeof v[0] === 'number')) return v;
  throw new OplibError('E_BAD_ARG', `${name} must be a vector of length ${T}`);
}
