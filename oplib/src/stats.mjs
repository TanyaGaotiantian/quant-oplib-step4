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
export function neumaierSum(arr, start = 0, end = arr.length - 1) {
  let sum = 0, c = 0;
  for (let i = start; i <= end; i++) {
    const x = arr[i];
    const t = sum + x;
    if (Math.abs(sum) >= Math.abs(x)) c += (sum - t) + x;
    else c += (x - t) + sum;
    sum = t;
  }
  return sum + c;
}
export function meanOf(arr, start = 0, end = arr.length - 1) {
  const n = end - start + 1;
  if (n <= 0) return NaN;
  for (let i = start; i <= end; i++) if (!Number.isFinite(arr[i])) return NaN;
  return neumaierSum(arr, start, end) / n;
}
export function sumOf(arr, start = 0, end = arr.length - 1) {
  const n = end - start + 1;
  if (n <= 0) return NaN;
  for (let i = start; i <= end; i++) if (!Number.isFinite(arr[i])) return NaN;
  return neumaierSum(arr, start, end);
}
// sample variance (ddof=1) over inclusive range, two-pass, NaN if n<2 or any non-finite
export function varianceOf(arr, start, end, ddof = 1) {
  const n = end - start + 1;
  if (n - ddof <= 0) return NaN;
  for (let i = start; i <= end; i++) if (!Number.isFinite(arr[i])) return NaN;
  const m = neumaierSum(arr, start, end) / n;
  let ss = 0, c = 0;
  for (let i = start; i <= end; i++) {
    const d = arr[i] - m;
    const sq = d * d;
    // compensated
    const t = ss + sq;
    if (Math.abs(ss) >= Math.abs(sq)) c += (ss - t) + sq; else c += (sq - t) + ss;
    ss = t;
  }
  const v = (ss + c) / (n - ddof);
  return v < 0 && v > -1e-15 ? 0 : v;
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
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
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
  return n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}
export function medianOf(arr, start, end) {
  const s = sortedWindow(arr, start, end);
  return s ? medianSorted(s) : NaN;
}
export function madAboutMean(arr, start, end) {
  if (!allFinite(arr, start, end)) return NaN;
  const m = meanOf(arr, start, end);
  let s = 0;
  for (let i = start; i <= end; i++) s += Math.abs(arr[i] - m);
  return s / (end - start + 1);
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
  const n = end - start + 1;
  if (n < 2) return NaN;
  for (let i = start; i <= end; i++) if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) return NaN;
  const ma = neumaierSum(a, start, end) / n;
  const mb = neumaierSum(b, start, end) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = start; i <= end; i++) {
    const da = a[i] - ma, db = b[i] - mb;
    sab += da * db; saa += da * da; sbb += db * db;
  }
  const den = Math.sqrt(saa * sbb);
  if (!(den > 0)) return NaN;
  const r = sab / den;
  return Math.max(-1, Math.min(1, r));
}
export function covarianceOf(a, b, start, end, ddof = 1) {
  const n = end - start + 1;
  if (n - ddof <= 0) return NaN;
  for (let i = start; i <= end; i++) if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) return NaN;
  const ma = neumaierSum(a, start, end) / n;
  const mb = neumaierSum(b, start, end) / n;
  let sab = 0;
  for (let i = start; i <= end; i++) sab += (a[i] - ma) * (b[i] - mb);
  return sab / (n - ddof);
}
// Bounded Gaussian elimination on an explicitly supplied square system.
export function solvePivoted(coefficients, rhs, pivotFloor) {
  const dimension = rhs.length;
  const augmented = coefficients.map((row, i) => [...row, rhs[i]]);
  for (let column = 0; column < dimension; column++) {
    let pivot = column;
    for (let row = column + 1; row < dimension; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivot][column])) pivot = row;
    }
    if (!Number.isFinite(augmented[pivot][column]) || Math.abs(augmented[pivot][column]) < pivotFloor) return null;
    [augmented[pivot], augmented[column]] = [augmented[column], augmented[pivot]];
    for (let row = column + 1; row < dimension; row++) {
      const factor = augmented[row][column] / augmented[column][column];
      if (factor === 0) continue;
      for (let k = column; k <= dimension; k++) augmented[row][k] -= factor * augmented[column][k];
    }
  }
  const result = new Array(dimension);
  for (let row = dimension - 1; row >= 0; row--) {
    let value = augmented[row][dimension];
    for (let column = row + 1; column < dimension; column++) value -= augmented[row][column] * result[column];
    if (Math.abs(augmented[row][row]) < pivotFloor) return null;
    result[row] = value / augmented[row][row];
  }
  return result.every(Number.isFinite) ? result : null;
}
// OLS y on x with intercept over inclusive range. Returns {slope, intercept, r2, sse, sst, xmean, ymean}
export function olsRange(y, x, start, end) {
  const n = end - start + 1;
  if (n < 2) return null;
  for (let i = start; i <= end; i++) if (!Number.isFinite(y[i]) || !Number.isFinite(x[i])) return null;
  const ym = neumaierSum(y, start, end) / n;
  const xm = neumaierSum(x, start, end) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = start; i <= end; i++) {
    const dx = x[i] - xm, dy = y[i] - ym;
    sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
  }
  if (!(sxx > 0)) return { slope: 0, intercept: ym, r2: 0, sse: syy, sst: syy, xmean: xm, ymean: ym };
  const slope = sxy / sxx;
  const intercept = ym - slope * xm;
  let sse = 0;
  for (let i = start; i <= end; i++) { const e = y[i] - (intercept + slope * x[i]); sse += e * e; }
  // r^2 = 1 - sse/sst; constant y -> 0 by documented convention
  let r2 = syy > 0 ? 1 - sse / syy : 0;
  if (r2 < 0 && r2 > -1e-12) r2 = 0;
  if (r2 > 1 && r2 < 1 + 1e-12) r2 = 1;
  return { slope, intercept, r2, sse, sst: syy, xmean: xm, ymean: ym };
}
// Sample skewness (adjusted Fisher-Pearson G1), n>=3
export function skewOf(arr, start, end) {
  const n = end - start + 1;
  if (n < 3 || !allFinite(arr, start, end)) return NaN;
  const m = neumaierSum(arr, start, end) / n;
  let s2 = 0, s3 = 0;
  for (let i = start; i <= end; i++) { const d = arr[i] - m; s2 += d * d; s3 += d * d * d; }
  if (!(s2 > 0)) return NaN;
  const m2 = s2 / n;
  const g1 = (s3 / n) / Math.pow(m2, 1.5);
  return Math.sqrt(n * (n - 1)) / (n - 2) * g1;
}
// Sample excess kurtosis G2, n>=4
export function kurtOf(arr, start, end) {
  const n = end - start + 1;
  if (n < 4 || !allFinite(arr, start, end)) return NaN;
  const m = neumaierSum(arr, start, end) / n;
  let s2 = 0, s4 = 0;
  for (let i = start; i <= end; i++) { const d = arr[i] - m; const d2 = d * d; s2 += d2; s4 += d2 * d2; }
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
