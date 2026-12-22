import { parse } from 'mathjs';
import { OplibError } from './errors.mjs';
import { INFIX_OPERATORS as OP_MAP, resolveOperator } from './ops/registry.mjs';
import { validateParameters } from './ops/contracts.mjs';
import { numOut, assertFiniteInput, mapBinary } from './util.mjs';
import { runCertificationRequest } from './certification.mjs';

const FORBIDDEN_NODES = new Set([
  'AssignmentNode', 'BlockNode', 'FunctionAssignmentNode', 'AccessorNode', 'IndexNode',
  'ObjectNode', 'ArrayNode', 'RangeNode', 'RelationalNode',
]);
function staticNumber(node) {
  if (node?.type === 'ParenthesisNode') return staticNumber(node.content);
  if (node?.type === 'ConstantNode') return node.value;
  if (node?.type === 'OperatorNode' && ['unaryMinus', 'unaryPlus'].includes(node.fn)) {
    const value = staticNumber(node.args[0]);
    return value === undefined || typeof value !== 'number' ? value : node.fn === 'unaryMinus' ? -value : value;
  }
  return undefined;
}

function label(node) { try { return node.toString({ parenthesis: 'all' }); } catch { return node.type; } }

function validateNode(node, symbols, opts, state) {
  if (!node || typeof node !== 'object') throw new OplibError('E_PARSE', 'invalid AST node');
  state.nodes++;
  if (FORBIDDEN_NODES.has(node.type)) throw new OplibError('E_FORBIDDEN_NODE', `AST node ${node.type} is not allowed in factor formulas`);
  switch (node.type) {
    case 'ConstantNode': {
      if (typeof node.value !== 'number' || !Number.isFinite(node.value)) {
        throw new OplibError('E_BAD_CONSTANT', `only finite numeric constants are allowed, got ${String(node.value)} (${typeof node.value})`);
      }
      return;
    }
    case 'SymbolNode': {
      if (!symbols || !symbols.has(node.name)) {
        throw new OplibError('E_UNKNOWN_SYMBOL', `unknown symbol "${node.name}"`, { available: symbols ? [...symbols] : [] });
      }
      state.symbols.add(node.name);
      return;
    }
    case 'ParenthesisNode': {
      validateNode(node.content, symbols, opts, state);
      return;
    }
    case 'OperatorNode': {
      const op = node.op;
      const unaryArith = node.fn === 'unaryMinus' || node.fn === 'unaryPlus';
      if (unaryArith) {
        if (node.args.length !== 1) throw new OplibError('E_ARITY', `unary ${op} expects 1 arg`);
        validateNode(node.args[0], symbols, opts, state);
        state.functions.add(node.fn === 'unaryMinus' ? 'neg' : 'pos');
        return;
      }
      if (!Object.hasOwn(OP_MAP, op)) throw new OplibError('E_FORBIDDEN_OP', `operator "${op}" is not allowed`);
      const arity = (op === 'not') ? 1 : 2;
      if (node.args.length !== arity) throw new OplibError('E_ARITY', `operator ${op} expects ${arity} args`);
      for (const arg of node.args) validateNode(arg, symbols, opts, state);
      state.functions.add(OP_MAP[op]);
      return;
    }
    case 'ConditionalNode': {
      validateNode(node.condition, symbols, opts, state);
      validateNode(node.trueExpr, symbols, opts, state);
      validateNode(node.falseExpr, symbols, opts, state);
      state.functions.add('ifelse');
      return;
    }
    case 'FunctionNode': {
      let name;
      if (node.fn && node.fn.type === 'SymbolNode') name = node.fn.name;
      else if (node.fn && node.fn.type === 'AccessorNode') throw new OplibError('E_FORBIDDEN_NODE', 'accessor function calls are not allowed');
      else throw new OplibError('E_PARSE', 'unsupported function node');
      const def = resolveOperator(name);
      if (!def) throw new OplibError('E_UNKNOWN_FUNCTION', `unknown operator "${name}"`, { hint: 'use `quant-opl catalog` to list allowed operators' });
      const n = node.args.length;
      if (def.minArgs !== null && n < def.minArgs) throw new OplibError('E_ARITY', `${name} expects at least ${def.minArgs} args, got ${n}`);
      if (!def.variadic && def.maxArgs !== null && n > def.maxArgs) throw new OplibError('E_ARITY', `${name} expects at most ${def.maxArgs} args, got ${n}`);
      if (def.variadic && def.maxArgs !== null && n > def.maxArgs) throw new OplibError('E_ARITY', `${name} expects at most ${def.maxArgs} args, got ${n}`);
      if (def.argumentPattern === 'pairs' && n % 2) throw new OplibError('E_ARITY', `${name} expects value/weight pairs`);
      // window constraints must be constant scalars
      if (opts.allowedWindows && opts.allowedWindows.length) {
        for (const wi of (def.windowArgs || [])) {
          if (wi >= n) continue;
          const arg = node.args[wi];
          if (arg.type !== 'ConstantNode' || typeof arg.value !== 'number') {
            throw new OplibError('E_WINDOW_NOT_CONSTANT', `${name} argument #${wi + 1} is a window and must be a numeric literal`);
          }
          if (!opts.allowedWindows.includes(arg.value)) {
            throw new OplibError('E_WINDOW_NOT_ALLOWED', `${name} window ${arg.value} is not in allowed set ${JSON.stringify(opts.allowedWindows)}`);
          }
        }
      }
      for (const la of (def.lagArgs || [])) {
        if (la >= n) continue;
        const arg = node.args[la];
        if (arg.type !== 'ConstantNode' || !Number.isInteger(arg.value) || arg.value < 0) {
          throw new OplibError('E_BAD_LAG', `${name} argument #${la + 1} must be a non-negative integer literal`);
        }
      }
      for (const arg of node.args) validateNode(arg, symbols, opts, state);
      validateParameters(def, i => staticNumber(node.args[i]));
      state.functions.add(def.name);
      return;
    }
    default:
      throw new OplibError('E_FORBIDDEN_NODE', `AST node type ${node.type} is not allowed`);
  }
}

export function parseFormula(expr) {
  if (typeof expr !== 'string' || !expr.trim()) throw new OplibError('E_PARSE', 'formula must be a non-empty string');
  if (expr.length > 20000) throw new OplibError('E_PARSE', 'formula too long');
  try { return parse(expr); } catch (e) { throw new OplibError('E_PARSE', `mathjs parse error: ${e.message}`, { expr }); }
}

export function compileFormula(expr, options = {}) {
  if (options.allowedWindows != null && (!Array.isArray(options.allowedWindows)
    || options.allowedWindows.some(w => !Number.isSafeInteger(w) || w < 1))) {
    throw new OplibError('E_BAD_ARG', 'allowedWindows must contain positive integer window sizes');
  }
  const ast = parseFormula(expr);
  const symbols = options.symbols instanceof Set ? options.symbols : new Set(options.symbols || []);
  const state = { nodes: 0, symbols: new Set(), functions: new Set() };
  validateNode(ast, symbols, options, state);
  return {
    expr, ast, astJson: ast.toJSON(),
    symbols: [...state.symbols], functions: [...state.functions], nodes: state.nodes,
    options: { ...options },
    evaluate(data, evalOptions = {}) { return evaluateCompiled(this, data, evalOptions); },
  };
}

function evalNode(node, data, ctx) {
  const value = evalNodeValue(node, data, ctx);
  ctx.trace?.(node, value);
  return value;
}

function evalNodeValue(node, data, ctx) {
  switch (node.type) {
    case 'ConstantNode': return node.value;
    case 'SymbolNode': {
      if (!(node.name in data)) throw new OplibError('E_MISSING_DATA', `data column "${node.name}" not supplied`);
      const v = data[node.name];
      if (typeof v === 'number') return v;
      if (Array.isArray(v)) return v;
      throw new OplibError('E_BAD_DATA', `data column "${node.name}" must be a number or array`);
    }
    case 'ParenthesisNode': return evalNode(node.content, data, ctx);
    case 'OperatorNode': {
      const unaryArith = node.fn === 'unaryMinus' || node.fn === 'unaryPlus';
      if (unaryArith) {
        const a = evalNode(node.args[0], data, ctx);
        if (node.fn === 'unaryMinus') return applyUnaryArith(a, x => -x);
        return a;
      }
      if (node.op === 'not' || node.args.length === 1) {
        const a = evalNode(node.args[0], data, ctx);
        const def = resolveOperator(OP_MAP[node.op]);
        if (!def) throw new OplibError('E_UNKNOWN_FUNCTION', `operator "${node.op}" is not implemented`);
        return evalOp(def, [a], ctx);
      }
      const a = evalNode(node.args[0], data, ctx);
      const b = evalNode(node.args[1], data, ctx);
      if (node.op === '+') return mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? x + y : NaN));
      if (node.op === '-') return mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? x - y : NaN));
      if (node.op === '*') return mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) ? x * y : NaN));
      if (node.op === '/') return mapBinary(a, b, (x, y) => (Number.isFinite(x) && Number.isFinite(y) && y !== 0 ? x / y : NaN));
      const name = OP_MAP[node.op];
      const def = resolveOperator(name);
      if (!def) throw new OplibError('E_UNKNOWN_FUNCTION', `operator "${node.op}" is not implemented`);
      return evalOp(def, [a, b], ctx);
    }
    case 'ConditionalNode': {
      const c = evalNode(node.condition, data, ctx);
      const a = evalNode(node.trueExpr, data, ctx);
      const b = evalNode(node.falseExpr, data, ctx);
      return evalOp(resolveOperator('ifelse'), [c, a, b], ctx);
    }
    case 'FunctionNode': {
      const name = node.fn.type === 'SymbolNode' ? node.fn.name : null;
      if (!name) throw new OplibError('E_FORBIDDEN_NODE', 'unsupported function call');
      const def = resolveOperator(name);
      if (!def) throw new OplibError('E_UNKNOWN_FUNCTION', `unknown operator "${name}"`);
      const args = node.args.map(arg => evalNode(arg, data, ctx));
      return evalOp(def, args, ctx);
    }
    default:
      throw new OplibError('E_FORBIDDEN_NODE', `cannot evaluate node type ${node.type}`);
  }
}
function applyUnaryArith(v, fn) {
  if (typeof v === 'number') return numOut(fn(v));
  if (Array.isArray(v[0])) return v.map(row => row.map(x => numOut(fn(x))));
  return v.map(x => numOut(fn(x)));
}
function evalOp(def, args, ctx) {
  try {
    return def.fn(args, ctx);
  } catch (e) {
    if (e instanceof OplibError) throw new OplibError(e.code, `operator ${def.name}: ${e.message}`, e.detail);
    throw new OplibError('E_OPERATOR_RUNTIME', `operator ${def.name} runtime error: ${e.message}`);
  }
}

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
  let T = evalOptions.T ?? null, N = null;
  const clean = Object.create(null);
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
  if (ctx.dates && ctx.dates.length !== T) throw new OplibError('E_BAD_DATA', `dates length ${ctx.dates.length} != ${T}`);
  return { clean, ctx };
}

export function finalizeEvaluation(out, { T, N }) {
  // normalise output to panel shape
  if (typeof out === 'number') out = new Array(T).fill(numOut(out));
  if (!Array.isArray(out)) throw new OplibError('E_BAD_OUTPUT', 'operator did not return a series');
  if (out.length !== T) throw new OplibError('E_BAD_OUTPUT', `output length ${out.length} != T=${T}`);
  const isMat = out.length > 0 && Array.isArray(out[0]);
  if (isMat) {
    if (N === null || out[0].length !== N) throw new OplibError('E_BAD_OUTPUT', 'output matrix entity count mismatch');
    out = out.map(row => row.map(numOut));
  } else {
    out = out.map(numOut);
  }
  return { values: out, shape: isMat ? `[${T},${N}]` : `[${T}]`, T, N: isMat ? N : 1 };
}

function evaluateCompiled(compiled, data, evalOptions = {}) {
  const options = { ...compiled.options, ...evalOptions };
  if (options.mode !== undefined && !['research', 'precision', 'strict'].includes(options.mode)) {
    throw new OplibError('E_BAD_ARG', 'mode must be research, precision, or strict');
  }
  if (options.purpose === 'backtest' || options.decision_at != null || options.mode === 'strict' || options.mode === 'precision') {
    if (options.purpose === 'backtest' && (!options.decision_at || !options.available_at)) {
      throw new OplibError('E_NEED_AVAILABILITY', 'backtest evaluation requires decision_at and available_at');
    }
    const cleanMissing = value => Array.isArray(value) ? value.map(cleanMissing)
      : typeof value === 'number' && Number.isNaN(value) ? null : value;
    return runCertificationRequest({
      formula: compiled.expr, columns: Object.fromEntries(Object.entries(data ?? {}).map(([name, value]) => [name, cleanMissing(value)])),
      dates: options.dates, available_at: options.available_at, decision_at: options.decision_at,
      computed_at: options.computed_at, uncertainty: options.uncertainty, policy: options.policy,
      allowed_windows: options.allowed_windows ?? options.allowedWindows,
      mode: options.mode === 'precision' && options.purpose !== 'backtest' ? 'precision' : 'strict',
    });
  }
  const { clean, ctx } = prepareEvaluation(data, options);
  const output = finalizeEvaluation(evalNode(compiled.ast, clean, ctx), ctx);
  if (options.mode === 'research' || options.diagnostics) {
    const status = value => ({ status: Number.isFinite(value) ? 'CANDIDATE' : 'NON_FINITE', candidate: value });
    output.rows = output.values.map(row => Array.isArray(row) ? row.map(status) : status(row));
    output.mode = 'research';
  }
  return output;
}
