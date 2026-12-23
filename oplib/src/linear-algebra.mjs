import { CompensatedSum, corrOf, standardizedSamples } from './stats.mjs';

// Symmetric upper bands of I + weight * DᵀD. Each row of D is the same
// stencil shifted one column; no dense matrix is allocated.
export function penalizedStencilGram(size, stencil, weight) {
  if (!Number.isFinite(weight) || weight < 0 || size < stencil.length) return null;
  const scale = Math.max(1,weight);
  const bands = stencil.map((_,i)=>new Array(size-i).fill(i === 0 ? 1/scale : 0));
  for (let i=0; i<=size-stencil.length; i++) {
    for (let a=0; a<stencil.length; a++) {
      for (let b=a; b<stencil.length; b++) bands[b-a][i+a] += (weight/scale)*stencil[a]*stencil[b];
    }
  }
  return { bands, scale };
}

// Banded Cholesky for an SPD system. Reject nonpositive or nonfinite pivots.
export function solveBandedPositiveDefinite(system, rhs) {
  if (!system || !rhs.every(Number.isFinite)) return null;
  const {bands,scale} = system;
  const n = rhs.length, width = bands.length-1;
  if (bands[0].length !== n) return null;
  const lower = bands.map(()=>new Array(n).fill(0));
  for (let i=0; i<n; i++) {
    for (let j=Math.max(0,i-width); j<=i; j++) {
      const acc = new CompensatedSum();
      acc.add(bands[i-j][j]);
      for (let k=Math.max(0,i-width); k<j; k++) acc.add(-lower[i-k][i]*lower[j-k][j]);
      const v = acc.value();
      if (i===j && (!(v>0) || !Number.isFinite(v))) return null;
      lower[i-j][i] = i===j ? Math.sqrt(v) : v/lower[0][j];
    }
  }
  const height = rhs.reduce((a,x)=>Math.max(a,Math.abs(x)),0);
  // Scale the RHS independently so intermediate solves can represent a large intercept.
  const divisor = height || 1;
  const x = new Array(n);
  for (let i=0; i<n; i++) {
    const acc = new CompensatedSum();
    acc.add((rhs[i]/divisor)/scale);
    for (let j=Math.max(0,i-width); j<i; j++) acc.add(-lower[i-j][i]*x[j]);
    x[i] = acc.value()/lower[0][i];
  }
  for (let i=n-1; i>=0; i--) {
    const acc = new CompensatedSum();
    acc.add(x[i]);
    for (let j=i+1; j<=Math.min(n-1,i+width); j++) acc.add(-lower[j-i][j]*x[j]);
    x[i] = acc.value()/lower[0][i];
  }
  return x.map(v=>v*divisor);
}

export function scaledCorrelationMatrix(columns) {
  const width=columns[0]?.length ?? 0;
  if (width<2 || columns.some(col=>!standardizedSamples(col,0,width-1))) return null;
  const matrix = columns.map((_,i)=>columns.map((_,j)=>i===j ? 1 : 0));
  for (let i=0; i<columns.length; i++) {
    for (let j=i+1; j<columns.length; j++) matrix[i][j]=matrix[j][i]=corrOf(columns[i],columns[j],0,width-1);
  }
  return matrix;
}

export function largestSymmetricEigenpair(A, sampleCount = A?.length, spend) {
  if (!A || A.some(row=>!row.every(Number.isFinite))) return null;
  const n = A.length;
  spend?.(n*n);
  if (n === 2 && A[0][0] === A[1][1]) {
    const r = A[0][1];
    if (!(Math.abs(r) > Number.EPSILON*sampleCount)) return null;
    return { value:A[0][0]+Math.abs(r), vector:[Math.SQRT1_2,Math.sign(r)*Math.SQRT1_2] };
  }
  const a = A.map(r => r.slice());
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  const tolerance = Number.EPSILON * n;
  let off = Infinity;
  for (let sweep = 0; sweep < 100; sweep++) {
    spend?.(n*n*n);
    off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (Math.sqrt(off) <= tolerance) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (a[p][q] === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.hypot(theta, 1));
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
  const second = Math.max(...a.map((row,i)=>i===best ? -Infinity : row[i]));
  if (Math.sqrt(off)>tolerance || a[best][best]-second <= tolerance*Math.abs(a[best][best])) return null;
  return { value: a[best][best], vector: v.map(row => row[best]) };
}

