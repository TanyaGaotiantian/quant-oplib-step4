import { mapUnary, mapBinary, mapTernary, numOut } from '../util.mjs';
import { OplibError } from '../errors.mjs';

const safeDiv = (a, b) => {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
  if (b === 0) return NaN;
  return numOut(a / b);
};
const powSafe = (a, b) => {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
  if (a === 0 && b < 0) return NaN;
  if (a < 0 && !Number.isInteger(b)) return NaN;
  if (a === 0 && b === 0) return 1;
  return numOut(Math.pow(a, b));
};
const logSafe = (x) => (Number.isFinite(x) && x > 0 ? Math.log(x) : NaN);
const sqrtSafe = (x) => (Number.isFinite(x) && x >= 0 ? Math.sqrt(x) : NaN);

function roundDecimal(x, places) {
  if (!Number.isInteger(places) || places < -308 || places > 308) {
    const scale = Math.pow(10, places);
    const scaled = x * scale;
    return numOut(Math.sign(scaled) * Math.round(Math.abs(scaled)) / scale);
  }
  // Shift the decimal digits without multiplication rounding onto or away
  // from a half tie. Input conversion is audited separately by certification.
  const [mantissa, exponent = '0'] = Math.abs(x).toString().split('e');
  const [whole, fraction = ''] = mantissa.split('.');
  const shift = Number(exponent) + places - fraction.length;
  if (shift >= 0) return x;
  const digits = BigInt(whole + fraction);
  const divisor = 10n ** BigInt(-shift);
  const magnitude = digits / divisor + (2n * (digits % divisor) >= divisor ? 1n : 0n);
  return numOut(Math.sign(x) * Number(`${magnitude}e${-places}`));
}

export const elementwiseOps = {
  abs: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? Math.abs(x) : NaN)) },
  sign: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? Math.sign(x) : NaN)) },
  floor: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? Math.floor(x) : NaN)) },
  ceil: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? Math.ceil(x) : NaN)) },
  round: { fn: (a, n = 0) => mapUnary(a, x => {
    if (!Number.isFinite(x)) return NaN;
    return roundDecimal(x, n);
  }) },
  exp: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? numOut(Math.exp(x)) : NaN)) },
  log: { fn: (a) => mapUnary(a, logSafe) },
  log10: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) && x > 0 ? Math.log10(x) : NaN)) },
  log2: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) && x > 0 ? Math.log2(x) : NaN)) },
  log1p: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) && x > -1 ? Math.log1p(x) : NaN)) },
  sqrt: { fn: (a) => mapUnary(a, sqrtSafe) },
  cbrt: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? numOut(Math.cbrt(x)) : NaN)) },
  tanh: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? Math.tanh(x) : NaN)) },
  sinh: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? numOut(Math.sinh(x)) : NaN)) },
  cosh: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? numOut(Math.cosh(x)) : NaN)) },
  sigmoid: { fn: (a) => mapUnary(a, x => {
    if (!Number.isFinite(x)) return NaN;
    if (x >= 0) { const e = Math.exp(-x); return 1 / (1 + e); }
    const e = Math.exp(x); return e / (1 + e);
  }) },
  relu: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? Math.max(0, x) : NaN)) },
  softplus: { fn: (a) => mapUnary(a, x => {
    if (!Number.isFinite(x)) return NaN;
    if (x > 30) return x;
    if (x < -30) return Math.exp(x);
    return Math.log1p(Math.exp(x));
  }) },
  clip: { fn: (x, lo, hi) => {
    if (typeof lo !== 'number' || typeof hi !== 'number' || Number.isNaN(lo) || Number.isNaN(hi) || lo > hi) throw new OplibError('E_BAD_ARG', `clip requires finite scalar lo<=hi`);
    return mapUnary(x, v => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : NaN));
  } },
  pow: { fn: (a, b) => mapBinary(a, b, powSafe) },
  min: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? Math.min(x, y) : NaN)) },
  max: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? Math.max(x, y) : NaN)) },
  div: { fn: (a, b) => mapBinary(a, b, safeDiv) },
  safe_div: { fn: (a, b) => mapBinary(a, b, safeDiv) },
  gt: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x > y ? 1 : 0) : NaN)) },
  ge: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x >= y ? 1 : 0) : NaN)) },
  lt: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x < y ? 1 : 0) : NaN)) },
  le: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x <= y ? 1 : 0) : NaN)) },
  eq: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x === y ? 1 : 0) : NaN)) },
  ne: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x !== y ? 1 : 0) : NaN)) },
  ifelse: { fn: (c, a, b) => mapTernary(c, a, b, (cc, aa, bb) => {
    if (!Number.isFinite(cc)) return NaN;
    return cc !== 0 ? aa : bb;
  }) },
  and: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? ((x !== 0 && y !== 0) ? 1 : 0) : NaN)) },
  or: { fn: (a, b) => mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? ((x !== 0 || y !== 0) ? 1 : 0) : NaN)) },
  not: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? (x === 0 ? 1 : 0) : NaN)) },
  isnan: { fn: (a) => mapUnary(a, x => (Number.isNaN(x) ? 1 : 0)) },
  isfinite: { fn: (a) => mapUnary(a, x => (Number.isFinite(x) ? 1 : 0)) },
  nan_to_num: { fn: (a, v = 0) => mapUnary(a, x => (Number.isFinite(x) ? x : v)) },
  threshold: { fn: (x, th) => mapUnary(x, v => (Number.isFinite(v) && typeof th === 'number' && Number.isFinite(th) ? (v > th ? 1 : 0) : NaN)) },
  sign_amplitude: { fn: (x, p) => mapUnary(x, v => {
    if (!Number.isFinite(v) || !Number.isFinite(p) || p <= 0) return NaN;
    return Math.sign(v) * Math.pow(Math.abs(v), p);
  }) },
};
