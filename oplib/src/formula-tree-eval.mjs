import { OplibError } from './errors.mjs';
import { mapUnary, mapBinary, mapTernary, numOut, assertFiniteInput } from './util.mjs';
import { OPS } from './ops/registry.mjs';

// Evaluate a generator tree produced by generateFormulaTree() using our own
// basic-operator semantics (no mathjs evaluation). The generator set is:
// + - * / exp ln sin cos < if, with constants and symbols as leaves.

const ALLOWED_OPS = new Set(['+', '-', '*', '/', 'exp', 'ln', 'sin', 'cos', '<', 'if']);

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
  const def = isGen ? null : OPS.get(node.op);
  if (!isGen && !def) throw new OplibError('E_FORBIDDEN_OP', `operator "${node.op}" is not a base operator`);
  if (isGen) {
    const expected = node.op === 'if' ? 3 : (['exp', 'ln', 'sin', 'cos'].includes(node.op) ? 1 : 2);
    if (!Array.isArray(node.args) || node.args.length !== expected) throw new OplibError('E_ARITY', `${node.op} expects ${expected} args`);
  } else {
    if (!Array.isArray(node.args)) throw new OplibError('E_BAD_TREE', `${node.op} args must be an array`);
    const n = node.args.length;
    if (def.minArgs !== null && n < def.minArgs) throw new OplibError('E_ARITY', `${node.op} expects at least ${def.minArgs} args, got ${n}`);
    if (def.maxArgs !== null && n > def.maxArgs) throw new OplibError('E_ARITY', `${node.op} expects at most ${def.maxArgs} args, got ${n}`);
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
    default: {
      const def = OPS.get(node.op);
      if (!def) throw new OplibError('E_FORBIDDEN_OP', `operator "${node.op}" is not a base operator`);
      return def.fn(args, ctx);
    }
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
