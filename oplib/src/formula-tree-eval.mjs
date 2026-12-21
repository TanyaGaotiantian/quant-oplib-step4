import { OplibError } from './errors.mjs';
import { mapUnary, mapBinary, mapTernary, numOut, assertFiniteInput } from './util.mjs';
import { OPS } from './ops/registry.mjs';
import { PRIMITIVE_SET, CONTROL_APPLY_OPS } from './minimal-basis.mjs';

// Evaluate a generator tree produced by generateFormulaTree() using our own
// basic-operator semantics (no mathjs evaluation). The generator set is:
// + - * / exp ln sin cos < if, with constants and symbols as leaves.

const ALLOWED_OPS = new Set(['+', '-', '*', '/', 'exp', 'ln', 'log1p', 'pow', 'round', 'sin', 'cos', '<', 'if', 'floor', 'isnan']);

function normalizeInput(v) {
  if (v === null || v === undefined) return NaN;
  if (Array.isArray(v)) return v.map(normalizeInput);
  return v;
}

function checkTree(node) {
  if (!node || typeof node !== 'object') throw new OplibError('E_BAD_TREE', 'invalid generator tree node');
  if (node.type === 'constant') {
    if (typeof node.value !== 'number' || !Number.isFinite(node.value)) throw new OplibError('E_BAD_CONSTANT', 'only finite numeric constants are allowed');
    return;
  }
  if (node.type === 'symbol') {
    if (typeof node.name !== 'string' || !node.name) throw new OplibError('E_BAD_TREE', 'symbol name missing');
    return;
  }
  if (node.type !== 'operator') throw new OplibError('E_BAD_TREE', `unknown node type ${node.type}`);
  const isGen = ALLOWED_OPS.has(node.op);
  if (!isGen && !PRIMITIVE_SET.has(node.op)) throw new OplibError('E_FORBIDDEN_OP', `operator "${node.op}" is not a minimal-basis primitive`);
  if (CONTROL_APPLY_OPS.has(node.op)) {
    if (typeof node.rule !== 'string' || !OPS.has(node.rule)) throw new OplibError('E_BAD_TREE', `${node.op} requires a valid control rule`);
    if (OPS.get(node.rule).category === 'base') throw new OplibError('E_BAD_TREE', `${node.op} rule "${node.rule}" must be a memory/panel operator`);
  }
  if (isGen) {
    const unary = ['exp','ln','log1p','sin','cos','floor','isnan'].includes(node.op);
    const expected = node.op === 'if' ? 3 : (unary ? 1 : 2);
    const ok = node.op === 'round' ? (Array.isArray(node.args) && (node.args.length === 1 || node.args.length === 2)) : (Array.isArray(node.args) && node.args.length === expected);
    if (!ok) throw new OplibError('E_ARITY', `${node.op} expects ${node.op === 'round' ? '1-2' : expected} args`);
  } else if (CONTROL_APPLY_OPS.has(node.op)) {
    if (!Array.isArray(node.args)) throw new OplibError('E_BAD_TREE', `${node.op} args must be an array`);
  } else {
    if (!Array.isArray(node.args)) throw new OplibError('E_BAD_TREE', `${node.op} args must be an array`);
  }
  for (const a of node.args) checkTree(a);
}

function evalNode(node, data, ctx) {
  if (node.type === 'constant') return node.value;
  if (node.type === 'symbol') {
    if (!(node.name in data)) throw new OplibError('E_MISSING_DATA', `data column "${node.name}" not supplied`);
    return data[node.name];
  }
  const args = node.args.map(a => evalNode(a, data, ctx));
  switch (node.op) {
    case '+': return mapBinary(args[0], args[1], (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? x + y : NaN));
    case '-': return mapBinary(args[0], args[1], (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? x - y : NaN));
    case '*': return mapBinary(args[0], args[1], (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? x * y : NaN));
    case '/': return mapBinary(args[0], args[1], (x, y) => (Number.isFinite(x) && Number.isFinite(y) && y !== 0 ? x / y : NaN));
    case '<': return mapBinary(args[0], args[1], (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? (x < y ? 1 : 0) : NaN));
    case 'exp': return mapUnary(args[0], x => (Number.isFinite(x) ? numOut(Math.exp(x)) : NaN));
    case 'ln': return mapUnary(args[0], x => (Number.isFinite(x) && x > 0 ? numOut(Math.log(x)) : NaN));
    case 'sin': return mapUnary(args[0], x => (Number.isFinite(x) ? numOut(Math.sin(x)) : NaN));
    case 'cos': return mapUnary(args[0], x => (Number.isFinite(x) ? numOut(Math.cos(x)) : NaN));
    case 'if': return mapTernary(args[0], args[1], args[2], (c, a, b) => (Number.isFinite(c) ? (c !== 0 ? a : b) : NaN));
    case 'floor': return mapUnary(args[0], x => (Number.isFinite(x) ? Math.floor(x) : NaN));
    case 'isnan': return mapUnary(args[0], x => (Number.isNaN(x) ? 1 : 0));
    case 'log1p': return mapUnary(args[0], x => (Number.isFinite(x) && x > -1 ? numOut(Math.log1p(x)) : NaN));
    case 'pow': return mapBinary(args[0], args[1], (a, b) => {
      if (!Number.isFinite(a) || !Number.isFinite(b)) return NaN;
      if (a === 0 && b < 0) return NaN;
      if (a < 0 && !Number.isInteger(b)) return NaN;
      if (a === 0 && b === 0) return 1;
      return numOut(Math.pow(a, b));
    });
    case 'round': { const n = args.length > 1 ? args[1] : 0; return mapUnary(args[0], x => (Number.isFinite(x) ? numOut(Math.round((x + Number.EPSILON * Math.sign(x)) * Math.pow(10, n)) / Math.pow(10, n)) : NaN)); }
    case 'lag': return OPS.get('delay').fn(args, ctx);
    case 'cal_lag': return OPS.get('cal_lag').fn(args, ctx);
    case 'row_index': {
      const T = ctx.T ?? 0; const out = new Array(T); for (let i = 0; i < T; i++) out[i] = i; return out;
    }
    case 'roll_sum': return OPS.get('ts_sum').fn(args, ctx);
    case 'roll_var': return OPS.get('ts_variance').fn(args, ctx);
    case 'roll_quantile': return OPS.get('ts_quantile').fn(args, ctx);
    case 'roll_rank': return OPS.get('ts_rank').fn(args, ctx);
    case 'roll_cov': return OPS.get('rolling_cov').fn(args, ctx);
    case 'rec_ema': return OPS.get('ema').fn(args, ctx);
    case 'window_apply': case 'state_apply': case 'panel_apply': case 'linear_apply': case 'special_apply': {
      const def = OPS.get(node.rule);
      if (!def) throw new OplibError('E_FORBIDDEN_OP', `unknown control rule "${node.rule}"`);
      return def.fn(args, ctx);
    }
    default: throw new OplibError('E_FORBIDDEN_OP', `operator "${node.op}" is not a minimal-basis primitive`);
  }
}

export function evaluateFormulaTree(generated, data, options = {}) {
  if (!generated || typeof generated !== 'object' || !generated.tree) throw new OplibError('E_BAD_TREE', 'evaluateFormulaTree expects the object returned by generateFormulaTree');
  checkTree(generated.tree);
  const clean = {};
  let T = options.T ?? null; let N = null;
  for (const [k, v0] of Object.entries(data || {})) {
    if (v0 === undefined) continue;
    const v = normalizeInput(v0);
    assertFiniteInput(v, `column ${k}`);
    if (typeof v === 'number') { clean[k] = v; continue; }
    if (!Array.isArray(v)) throw new OplibError('E_BAD_DATA', `column ${k} must be array or scalar`);
    if (v.length === 0) { clean[k] = v; if (T === null) T = 0; continue; }
    if (Array.isArray(v[0])) {
      const n = v[0].length;
      if (T === null) T = v.length; else if (v.length !== T) throw new OplibError('E_BAD_DATA', `column ${k} time length ${v.length} != ${T}`);
      if (N === null) N = n; else if (n !== N) throw new OplibError('E_BAD_DATA', `column ${k} entity count ${n} != ${N}`);
      for (const row of v) if (row.length !== n) throw new OplibError('E_BAD_DATA', `column ${k} ragged matrix`);
    } else {
      if (T === null) T = v.length; else if (v.length !== T) throw new OplibError('E_BAD_DATA', `column ${k} time length ${v.length} != ${T}`);
    }
    clean[k] = v;
  }
  T = T ?? 0;
  const dates = options.dates || null;
  if (dates && dates.length !== T) throw new OplibError('E_BAD_DATA', `dates length ${dates.length} != T=${T}`);
  let out = evalNode(generated.tree, clean, { T, N, dates });
  if (typeof out === 'number') out = new Array(T).fill(numOut(out));
  if (!Array.isArray(out)) throw new OplibError('E_BAD_OUTPUT', 'generator tree did not return a series');
  if (out.length !== T) throw new OplibError('E_BAD_OUTPUT', `output length ${out.length} != T=${T}`);
  const isMat = out.length > 0 && Array.isArray(out[0]);
  if (isMat) {
    if (N === null || out[0].length !== N) throw new OplibError('E_BAD_OUTPUT', 'output matrix entity count mismatch');
    out = out.map(row => row.map(numOut));
  } else out = out.map(numOut);
  return { values: out, shape: isMat ? `[${T},${N}]` : `[${T}]`, T, N: isMat ? N : 1, symbols: generated.symbols, functions: generated.functions, nodes: generated.nodes };
}
