import { OplibError } from './errors.mjs';
import { assertFiniteInput } from './util.mjs';

function normalizeInput(v) {
  // JSON has no NaN: Python bridge / CLI JSON encodes missing values as null.
  // Convert null/undefined recursively to IEEE NaN so every operator uses strict NaN semantics.
  if (v === null || v === undefined) return NaN;
  if (Array.isArray(v)) return v.map(normalizeInput);
  if (typeof v === 'number') return v;
  if (typeof v === 'string' && /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(v.trim())) return Number(v);
  throw new OplibError('E_BAD_VALUE', 'data values must be numeric, decimal text, or missing');
}

export function prepareEvaluation(data, evalOptions = {}) {
  if (data != null && (typeof data !== 'object' || Array.isArray(data))) throw new OplibError('E_BAD_DATA', 'columns must be a mapping');
  if (evalOptions.T != null && (!Number.isSafeInteger(evalOptions.T) || evalOptions.T < 0)) throw new OplibError('E_BAD_DATA', 'T must be a nonnegative integer');
  let T = evalOptions.T ?? null, N = null;
  const clean = Object.create(null);
  for (const [k, v0] of Object.entries(data || {})) {
    if (v0 === undefined) continue;
    const v = normalizeInput(v0);
    assertFiniteInput(v, `column ${k}`);
    if (typeof v === 'number') { clean[k] = v; continue; }
    if (!Array.isArray(v)) throw new OplibError('E_BAD_DATA', `column ${k} must be array or scalar`);
    if (v.length === 0) { if (T != null && T !== 0) throw new OplibError('E_BAD_DATA', `column ${k} time length differs`); clean[k] = v; T = 0; continue; }
    if (Array.isArray(v[0])) {
      const n = v[0].length;
      if (!n) throw new OplibError('E_BAD_DATA', 'panel rows must contain at least one entity');
      if (T === null) T = v.length; else if (v.length !== T) throw new OplibError('E_BAD_DATA', `column ${k} time length ${v.length} != ${T}`);
      if (N === null) N = n; else if (n !== N) throw new OplibError('E_BAD_DATA', `column ${k} entity count ${n} != ${N}`);
      for (const row of v) if (!Array.isArray(row) || row.length !== n || row.some(x => typeof x !== 'number')) throw new OplibError('E_BAD_DATA', `column ${k} ragged matrix`);
    } else {
      if (v.some(x => typeof x !== 'number')) throw new OplibError('E_BAD_DATA', `column ${k} mixes vector and matrix rows`);
      if (T === null) T = v.length; else if (v.length !== T) throw new OplibError('E_BAD_DATA', `column ${k} time length ${v.length} != ${T}`);
    }
    clean[k] = v;
  }
  T = T ?? evalOptions.dates?.length ?? 0;
  const ctx = {
    T, N, dates: evalOptions.dates || null, trace: evalOptions.trace,
  };
  if (ctx.dates && (!Array.isArray(ctx.dates) || ctx.dates.length !== T)) throw new OplibError('E_BAD_DATA', `dates length ${ctx.dates.length} != ${T}`);
  return { clean, ctx };
}

