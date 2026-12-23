// Numerically careful scalar statistics primitives. Every function defines NaN edge behaviour explicitly.
// High-accuracy real erf/erfc (series for small |x|, continued fraction for tails).
export function erf(x) {
  if (Number.isNaN(x)) return NaN;
  if (x === Infinity) return 1;
  if (x === -Infinity) return -1;
  if (x === 0) return 0;
  if (Math.abs(x) <= 2.5) {
    // power series with Kahan-like accumulation
    let x2 = x * x, term = x, sum = x;
    for (let n = 1; n < 200; n++) {
      term *= -x2 / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-18 * Math.abs(sum)) break;
    }
    return 2 / Math.sqrt(Math.PI) * sum;
  }
  const s = Math.sign(x);
  return s * (1 - erfcPos(Math.abs(x)));
}
export function erfc(x) {
  if (Number.isNaN(x)) return NaN;
  if (x === Infinity) return 0;
  if (x === -Infinity) return 2;
  if (x >= 0) return x <= 2.5 ? 1 - erf(x) : erfcPos(x);
  return 1 + erf(-x);
}
function erfcPos(x) {
  // x > 0: erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
  // modified Lentz continued fraction
  const tiny = 1e-300;
  let f = x, C = x, D = 0;
  // continued fraction with a_n = n/2, b_n = x alternating? Use standard NR: b0=x; a_n=n/2; terms x, x...
  // erfc(x) = exp(-x^2)/sqrt(pi) * [1/(x + a1/(x + a2/(x + ...)))]
  // Lentz on denominators b_j=x, numerators a_j=j/2
  f = x; C = x; D = 0;
  for (let j = 1; j < 200; j++) {
    const a = j / 2;
    D = x + a * D;
    if (Math.abs(D) < tiny) D = tiny;
    C = x + a / C;
    if (Math.abs(C) < tiny) C = tiny;
    D = 1 / D;
    const delta = C * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  return Math.exp(-x * x) / Math.sqrt(Math.PI) / f;
}

export function kahanSum(values) {
  let sum = 0, c = 0;
  for (const x of values) {
    const y = x - c;
    const t = sum + y;
    c = (t - sum) - y;
    sum = t;
  }
  return sum;
}
export class CompensatedSum {
  constructor() { this.sum = 0; this.correction = 0; }
  add(x) {
    const t = this.sum + x;
    this.correction += Math.abs(this.sum) >= Math.abs(x) ? (this.sum - t) + x : (x - t) + this.sum;
    this.sum = t;
  }
  value() { return this.sum + this.correction; }
}

function scaleExponent(magnitude) {
  return magnitude === 0 ? 0 : Math.min(1023, Math.floor(Math.log2(magnitude)));
}

export function scaleByPower(value, exponent) {
  if (value === 0 || !Number.isFinite(value)) return value;
  while (exponent > 1023) { value *= 2 ** 1023; exponent -= 1023; }
  while (exponent < -1022) { value *= 2 ** -1022; exponent += 1022; }
  return value * 2 ** exponent;
}

export function mappedSum(start, end, term) {
  const accumulator = new CompensatedSum();
  for (let i = start; i <= end; i++) accumulator.add(term(i));
  const result = accumulator.value();
  if (Number.isFinite(result)) return result;
  let magnitude = 0;
  for (let i = start; i <= end; i++) {
    const value = term(i);
    if (!Number.isFinite(value)) return NaN;
    magnitude = Math.max(magnitude, Math.abs(value));
  }
  const scale = 2 ** scaleExponent(magnitude);
  const normalized = new CompensatedSum();
  for (let i = start; i <= end; i++) normalized.add(term(i) / scale);
  return normalized.value() * scale;
}

export function neumaierSum(arr, start = 0, end = arr.length - 1) {
  return mappedSum(start, end, i => arr[i]);
}

export function meanOf(arr, start = 0, end = arr.length - 1) {
  const n = end - start + 1;
  if (n <= 0) return NaN;
  const sum = neumaierSum(arr, start, end);
  if (Number.isFinite(sum)) return sum / n;
  let scale = 0;
  for (let i=start; i<=end; i++) {
    if (!Number.isFinite(arr[i])) return NaN;
    scale = Math.max(scale,Math.abs(arr[i]));
  }
  return (mappedSum(start,end,i=>arr[i]/scale)/n)*scale;
}

export function sumOf(arr, start = 0, end = arr.length - 1) {
  return end < start ? NaN : neumaierSum(arr, start, end);
}

// Shift before scaling to retain small variations around a large common offset.
// Use original values divided by a power of two only if a shifted value overflows.
export function centeredSamples(arr, start, end) {
  const n = end - start + 1;
  if (n <= 0) return null;
  const anchor = arr[start];
  let spread = 0, height = 0;
  for (let i = start; i <= end; i++) {
    const value = arr[i];
    if (!Number.isFinite(value)) return null;
    height = Math.max(height, Math.abs(value));
    spread = Math.max(spread, Math.abs(value - anchor));
  }
  const overflowed = !Number.isFinite(spread);
  const exponent = scaleExponent(overflowed ? height : spread);
  const scale = 2 ** exponent;
  const origin = overflowed ? anchor / scale : anchor;
  const shifted = Array.from({ length: n }, (_, j) =>
    overflowed ? arr[start+j] / scale - origin : (arr[start+j] - origin) / scale);
  const mean = neumaierSum(shifted) / n;
  return { exponent, values: shifted.map(x => x - mean) };
}

const squares = (xs) => mappedSum(0, xs.length - 1, i => xs[i] * xs[i]);
const dot = (xs, ys) => mappedSum(0, xs.length - 1, i => xs[i] * ys[i]);

export function varianceOf(arr, start, end, ddof = 1) {
  const samples = centeredSamples(arr,start,end);
  const divisor = end - start + 1 - ddof;
  return samples && divisor > 0
    ? scaleByPower(squares(samples.values) / divisor, 2 * samples.exponent) : NaN;
}

export function stdOf(arr, start, end, ddof = 1) {
  const samples = centeredSamples(arr,start,end);
  const divisor = end - start + 1 - ddof;
  return samples && divisor > 0
    ? scaleByPower(Math.sqrt(squares(samples.values) / divisor), samples.exponent) : NaN;
}

export function zscoreOf(arr, start, end) {
  const samples = centeredSamples(arr,start,end);
  if (!samples || end <= start) return NaN;
  const sd = Math.sqrt(squares(samples.values) / (end-start));
  return sd > 0 ? samples.values.at(-1) / sd : NaN;
}

export function quadraticMean(values, divisor = values.length) {
  if (divisor <= 0 || !values.length) return NaN;
  let magnitude = 0;
  for (const x of values) {
    if (!Number.isFinite(x)) return NaN;
    magnitude = Math.max(magnitude, Math.abs(x));
  }
  if (magnitude === 0) return 0;
  const scale = 2 ** scaleExponent(magnitude);
  return Math.sqrt(mappedSum(0, values.length-1, i => (values[i]/scale) ** 2) / divisor) * scale;
}

export function blend(previous, current, weight) {
  if (weight === 1) return current;
  if (weight === 0 || previous === current) return previous;
  const change = current - previous;
  return Number.isFinite(change) && Math.sign(previous) === Math.sign(current)
    ? previous + weight * change : (1 - weight) * previous + weight * current;
}

export function logRatio(x, y) {
  if (!(x > 0 && y > 0) || !Number.isFinite(x) || !Number.isFinite(y)) return NaN;
  const change = (x-y)/y;
  return Math.abs(change) <= 0.5 ? Math.log1p(change) : Math.log(x)-Math.log(y);
}

export function sortedWindow(arr, start, end) {
  const out = new Array(end - start + 1);
  for (let i = start; i <= end; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) return null;
    out[i - start] = v;
  }
  out.sort((a, b) => a - b);
  return out;
}
// numpy default linear quantile (type 7) on already sorted finite array
export function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0 || !Number.isFinite(q) || q < 0 || q > 1) return NaN;
  if (n === 1) return sorted[0];
  const pos = (n - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return blend(sorted[lo], sorted[hi], pos - lo);
}
export function quantileOf(arr, start, end, q) {
  const s = sortedWindow(arr, start, end);
  if (!s) return NaN;
  return quantileSorted(s, q);
}
export function medianSorted(sorted) {
  const n = sorted.length;
  if (n === 0) return NaN;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid] : blend(sorted[mid - 1], sorted[mid], 0.5);
}
export function medianOf(arr, start, end) {
  const s = sortedWindow(arr, start, end);
  return s ? medianSorted(s) : NaN;
}
export function madAboutMean(arr, start, end) {
  if (!allFinite(arr, start, end)) return NaN;
  const m = meanOf(arr, start, end);
  return mappedSum(start, end, i => Math.abs(arr[i] - m) / (end - start + 1));
}
export function medianAbsDevOf(arr, start, end) {
  const s = sortedWindow(arr, start, end);
  if (!s) return NaN;
  const med = medianSorted(s);
  const dev = new Array(s.length);
  for (let i = 0; i < s.length; i++) dev[i] = Math.abs(s[i] - med);
  dev.sort((a, b) => a - b);
  return medianSorted(dev);
}
export function allFinite(arr, start, end) {
  for (let i = start; i <= end; i++) if (!Number.isFinite(arr[i])) return false;
  return true;
}
// Pearson correlation over inclusive range; NaN if n<2 or zero variance (0/0 undefined)
export function corrOf(a, b, start, end) {
  if (end <= start) return NaN;
  const x = centeredSamples(a,start,end), y = centeredSamples(b,start,end);
  if (!x || !y) return NaN;
  if (end === start+1) {
    const sx = Math.sign(x.values[1]), sy = Math.sign(y.values[1]);
    return sx && sy ? sx * sy : NaN;
  }
  const den = Math.sqrt(squares(x.values) * squares(y.values));
  // Projection can round one ulp outside the range of Pearson correlation.
  return den > 0 ? Math.max(-1, Math.min(1, dot(x.values,y.values) / den)) : NaN;
}

export function covarianceOf(a, b, start, end, ddof = 1) {
  const divisor = end-start+1-ddof;
  if (divisor <= 0) return NaN;
  const x = centeredSamples(a,start,end), y = centeredSamples(b,start,end);
  return x && y ? scaleByPower(dot(x.values,y.values)/divisor,x.exponent+y.exponent) : NaN;
}

// Column-pivoted Householder QR on centered regressors. Residuals are produced
// by projecting in Q coordinates, avoiding coefficient reconstruction at large offsets.
export function qrResidual(y, predictors) {
  const n = y.length, m = predictors.length;
  const outcome = centeredSamples(y,0,n-1);
  const columns = predictors.map(x => centeredSamples(x,0,n-1)?.values);
  if (!outcome || n <= m || columns.some(c => !c)) return null;
  const qy = outcome.values.slice(), reflectors = [];
  let rankScale;
  for (let k = 0; k < m; k++) {
    let pivot = k, norm = 0;
    for (let j = k; j < m; j++) {
      const column = columns[j];
      const candidate = Math.sqrt(mappedSum(k,n-1,i=>column[i]**2));
      if (candidate > norm) { pivot = j; norm = candidate; }
    }
    rankScale ??= norm;
    // Backward-error scale for this design and working precision.
    if (!(norm > Number.EPSILON * Math.max(n,m) * rankScale)) return null;
    [columns[k],columns[pivot]] = [columns[pivot],columns[k]];
    const v = columns[k].slice(k);
    v[0] += v[0] < 0 ? -norm : norm;
    const denom = squares(v);
    function reflect(vector) {
      const weight = (2/denom) * mappedSum(k,n-1,i=>v[i-k]*vector[i]);
      for (let i = k; i < n; i++) vector[i] -= weight * v[i-k];
    }
    for (let j = k+1; j < m; j++) reflect(columns[j]);
    reflect(qy);
    reflectors.push(reflect);
  }
  // Projection onto the orthogonal complement of the regressor columns.
  for (let j = 0; j < m; j++) qy[j] = 0;
  for (let j = reflectors.length-1; j >= 0; j--) reflectors[j](qy);
  return qy.map(v=>scaleByPower(v,outcome.exponent));
}

export function standardizedSamples(values,start,end) {
  const center = centeredSamples(values,start,end);
  if (!center || end <= start) return null;
  const sd = Math.sqrt(squares(center.values)/(end-start));
  return sd > 0 ? center.values.map(x=>x/sd) : null;
}

export function simpleReturn(value, base) {
  if (!Number.isFinite(value) || !Number.isFinite(base) || base === 0) return NaN;
  const delta = value - base;
  return Number.isFinite(delta) ? delta/base : value/base-1;
}

export function sumProducts(values,weights) {
  const out = mappedSum(0,values.length-1,i=>values[i]*weights[i]);
  if (Number.isFinite(out)) return out;
  let magnitudeX = 0, magnitudeW = 0;
  for (let i=0; i<values.length; i++) {
    if (!Number.isFinite(values[i]) || !Number.isFinite(weights[i])) return NaN;
    magnitudeX = Math.max(magnitudeX,Math.abs(values[i]));
    magnitudeW = Math.max(magnitudeW,Math.abs(weights[i]));
  }
  const expX=scaleExponent(magnitudeX), expW=scaleExponent(magnitudeW);
  const sx=2**expX, sw=2**expW;
  return scaleByPower(mappedSum(0,values.length-1,i=>(values[i]/sx)*(weights[i]/sw)),expX+expW);
}
export function weightedMean(values, weights) {
  const weightScale = weights.reduce((scale,w)=>Math.max(scale,Math.abs(w)),0);
  if (!(weightScale > 0)) return NaN;
  const normalized = weights.map(w=>w/weightScale);
  const denominator = neumaierSum(normalized);
  if (denominator === 0) return NaN;
  const numerator = sumProducts(values,normalized);
  if (Number.isFinite(numerator)) return numerator/denominator;
  const valueScale = values.reduce((scale,x)=>Math.max(scale,Math.abs(x)),0);
  if (!(valueScale > 0) || !Number.isFinite(valueScale)) return NaN;
  return (sumProducts(values.map(x=>x/valueScale),normalized)/denominator)*valueScale;
}

export function signedChangeShare(gain, loss, mode) {
  const scale = Math.max(gain,loss);
  if (!Number.isFinite(scale)) return NaN;
  if (scale === 0) return mode === 'rsi' ? 50 : 0;
  const g = gain/scale, l = loss/scale;
  return 100 * ((mode === 'rsi' ? g : g-l)/(g+l));
}
// OLS y on x with intercept over inclusive range. Returns {slope, intercept, r2, sse, sst, xmean, ymean}
export function olsRange(y, x, start, end) {
  const n = end - start + 1;
  if (n < 2) return null;
  for (let i = start; i <= end; i++) if (!Number.isFinite(y[i]) || !Number.isFinite(x[i])) return null;
  const xs = centeredSamples(x,start,end), ys = centeredSamples(y,start,end);
  if (!xs || !ys) return null;
  const vx = xs.values, vy = ys.values, sxx = squares(vx), syy = squares(vy);
  const xm = meanOf(x,start,end), ym = meanOf(y,start,end);
  const normalizedSlope = sxx > 0 ? dot(vx,vy)/sxx : 0;
  const slope = scaleByPower(normalizedSlope,ys.exponent-xs.exponent);
  const errors = vy.map((v,i)=>v-normalizedSlope*vx[i]);
  const sse = squares(errors);
  return { slope, intercept: ym-slope*xm, residual: scaleByPower(errors.at(-1),ys.exponent),
    r2: syy > 0 && sxx > 0 ? Math.max(0,Math.min(1,1-sse/syy)) : 0, sxx };
}
// Sample skewness (adjusted Fisher-Pearson G1), n>=3
export function skewOf(arr, start, end) {
  const n = end - start + 1;
  if (n < 3 || !allFinite(arr, start, end)) return NaN;
  const {values} = centeredSamples(arr,start,end);
  const s2 = squares(values), s3 = mappedSum(0,n-1,i=>values[i]**3);
  if (!(s2 > 0)) return NaN;
  const m2 = s2 / n;
  const g1 = (s3 / n) / Math.pow(m2, 1.5);
  return Math.sqrt(n * (n - 1)) / (n - 2) * g1;
}
// Sample excess kurtosis G2, n>=4
export function kurtOf(arr, start, end) {
  const n = end - start + 1;
  if (n < 4 || !allFinite(arr, start, end)) return NaN;
  const {values} = centeredSamples(arr,start,end);
  const s2 = squares(values), s4 = mappedSum(0,n-1,i=>values[i]**4);
  if (!(s2 > 0)) return NaN;
  const m2 = s2 / n;
  const g2 = (s4 / n) / (m2 * m2) - 3;
  return (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6);
}
// inverse normal CDF, Acklam + Halley refinement
export function normCdf(x) {
  if (Number.isNaN(x)) return NaN;
  if (x === Infinity) return 1;
  if (x === -Infinity) return 0;
  return 0.5 * erfc(-x / Math.SQRT2);
}
export function normPpf(p) {
  if (Number.isNaN(p) || p < 0 || p > 1) return NaN;
  if (p === 0) return -Infinity; // callers clamp or handle
  if (p === 1) return Infinity;
  const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
  const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
  const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
  const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
  const plow = 0.02425, phigh = 1 - plow;
  let x;
  if (p < plow) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= phigh) {
    const q = p - 0.5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  // Halley refinement using erfc for full double precision
  for (let i = 0; i < 2; i++) {
    const e = normCdf(x) - p;
    const u = e * Math.sqrt(2 * Math.PI) * Math.exp(0.5 * x * x);
    x = x - u / (1 + 0.5 * x * u);
  }
  return x;
}

export function powerIncrement(logBase, exponent) {
  if (!Number.isFinite(logBase) || !Number.isFinite(exponent)) return NaN;
  const z = exponent * logBase;
  if (z === 0) return logBase;
  const increment = Math.expm1(z);
  if (Math.abs(z) <= 0.5) return logBase * (increment / z);
  if (increment === Infinity) return Math.sign(exponent) * Math.exp(z - Math.log(Math.abs(exponent)));
  return increment / exponent;
}
