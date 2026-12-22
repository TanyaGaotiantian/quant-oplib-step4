import { compileFormula, parseFormula, prepareEvaluation, finalizeEvaluation } from './ast.mjs';
import { OplibError } from './errors.mjs';
import { INFIX_OPERATORS, resolveOperator } from './ops/registry.mjs';
import { validateParameters } from './ops/contracts.mjs';
import { fundamentalOperations, literal, op as primitive } from './ops/expansions.mjs';
import { applyTS1, calendarLagIndices, vecOrMat } from './ops/timeseries.mjs';
import { neumaierSum, solvePivoted } from './stats.mjs';
import { isMatrix, mapBinary, mapUnary, numOut } from './util.mjs';

const MAX_NODES = 10000;
const MAX_DEPTH = 256;
const IR_NAMES = { ln: 'log', if: 'ifelse', '<': 'lt' };
const ARITHMETIC = { '+': (a, b) => a + b, '-': (a, b) => a - b, '*': (a, b) => a * b };
const missing = NaN;

function depthCheck(depth) {
  if (depth > MAX_DEPTH) throw new OplibError('E_TREE_LIMIT', `formula tree exceeds depth ${MAX_DEPTH}`);
}

function discoverSymbols(ast) {
  const symbols = new Set();
  ast.traverse((node, path) => {
    if (node.type === 'SymbolNode' && path !== 'fn') symbols.add(node.name);
  });
  return [...symbols];
}

function buildFormulaTree(expr, options) {
  const symbols = options.symbols ?? discoverSymbols(parseFormula(expr));
  const compiled = compileFormula(expr, { ...options, symbols });
  const { ast } = compiled;
  const checks = [];
  const unresolved = new Map();
  const functions = new Set();
  const nodeIds = new WeakMap();
  let nodes = 0;

  function call(name, args, depth, infix = false) {
    const operator = resolveOperator(name);
    const supplied = args.map(child => lower(child, depth + 1));
    if (operator?.parameterConstraints.length) checks.push({ operator, args: supplied });
    if (operator?.expand) return operator.expand(...supplied);
    if (infix && fundamentalOperations.has(name)) return primitive(name, ...supplied);
    const reason = operator?.expansionRule.reason ?? 'No verified structural rule is registered for this operator.';
    if (!options.allowPartial) throw new OplibError('E_UNEXPANDED_OP', `${name}: ${reason}`);
    unresolved.set(name, reason);
    return { type: 'unexpanded', op: name, args: supplied, reason };
  }

  function lower(node, depth) {
    depthCheck(depth);
    switch (node.type) {
      case 'ConstantNode': return literal(node.value);
      case 'SymbolNode': return { type: 'symbol', name: node.name };
      case 'ParenthesisNode': return lower(node.content, depth + 1);
      case 'ConditionalNode':
        return call('ifelse', [node.condition, node.trueExpr, node.falseExpr], depth);
      case 'OperatorNode': {
        if (node.fn === 'unaryMinus') return primitive('-', literal(0), lower(node.args[0], depth + 1));
        if (node.fn === 'unaryPlus') return lower(node.args[0], depth + 1);
        const name = ['+', '-', '*', '/', '<'].includes(node.op) ? node.op : INFIX_OPERATORS[node.op];
        return call(name, node.args, depth, true);
      }
      case 'FunctionNode': return call(node.fn.name, node.args, depth);
      default: throw new OplibError('E_FORBIDDEN_NODE', `unsupported expression node ${node.type}`);
    }
  }

  function copyTree(node, depth = 0) {
    depthCheck(depth);
    if (++nodes > MAX_NODES) throw new OplibError('E_TREE_LIMIT', `formula tree exceeds ${MAX_NODES} nodes`);
    if (!nodeIds.has(node)) nodeIds.set(node, nodes - 1);
    if (node.op) functions.add(node.op);
    if (!node.args) return { ...node };
    return { ...node, args: node.args.map(child => copyTree(child, depth + 1)) };
  }
  const program = lower(ast, 0);
  const tree = copyTree(program);
  const result = { expr, tree, symbols: compiled.symbols, functions: [...functions], nodes,
    complete: unresolved.size === 0, unresolved: [...unresolved].map(([name, reason]) => ({ name, reason })) };
  return { result, program, checks, nodeIds };
}

export function generateFormulaTree(expr, options = {}) {
  return buildFormulaTree(expr, options).result;
}

function expandedPoint(name, args, ctx) {
  if (Object.hasOwn(ARITHMETIC, name)) return mapBinary(...args, (a, b) =>
    Number.isFinite(a) && Number.isFinite(b) ? ARITHMETIC[name](a, b) : missing);
  if (name === 'expm1') return mapUnary(args[0], x => Number.isFinite(x) ? Math.expm1(x) : missing);
  return resolveOperator(IR_NAMES[name] ?? (name === '/' ? 'safe_div' : name)).fn(args, ctx);
}

// Visit an operator expression over an explicitly bounded sample range.
function localValue(node, scope, at, global) {
  scope.spend();
  const value = evaluateLocal(node, scope, at, global);
  if (scope.record && node.op) scope.record(node, value, scope.anchor, at);
  return value;
}

function evaluateLocal(node, scope, at, global) {
  const { type, op, args } = node;
  if (type === 'sample') return scope.inputs[node.index][node.at === 'anchor' ? scope.anchor : at];
  if (type === 'binding') return scope.bindings[node.name];
  if (type === 'constant') return node.value;
  if (type === 'matrix') return args.map(child => localValue(child, scope, at, global));
  if (type === 'operator') return expandedPoint(op, args.map(child => localValue(child, scope, at, global)));
  if (type === 'scope') {
    const bindings = Object.create(scope.bindings);
    bindings[node.name] = localValue(args[0], scope, at, global);
    return localValue(args[1], { ...scope, bindings }, at, global);
  }
  if (type === 'index') {
    if (op === 'row') return at;
    if (op === 'window_position') return at - scope.start + 1;
    const array = localValue(args[0], scope, at, global);
    return op === 'length' ? array.length : array[localValue(args[1], scope, at, global)];
  }
  if (type === 'iteration' && op === 'prefix_sum') {
    const values = localValue(args[0], scope, at, global);
    const count = localValue(args[1], scope, at, global);
    let acc = 0;
    for (let i = 0; i < count; i++) acc += values[i];
    return acc;
  }
  if (type === 'iteration' && op === 'pivoted_gaussian') {
    const [a, rhs, limit] = args.map(child => localValue(child, scope, at, global));
    return solvePivoted(a, rhs, limit) ?? rhs.map(() => missing);
  }
  if (type === 'iteration' && op === 'map_entities') {
    return Array.from({ length: scope.bindings.width }, (_, i) => numOut(localValue(args[0], scope, i, global)));
  }
  if (type === 'sort' || type === 'reduce') {
    const values = [];
    for (let i = scope.start; i <= scope.end; i++) values.push(localValue(args[0], scope, i, global));
    if (type === 'sort') return values.sort((a, b) => a - b);
    if (op === 'compensated_sum') return neumaierSum(values, 0, values.length - 1);
    if (op === 'sum') return values.reduce((a, b) => a + b, 0);
    const lower = op === 'min';
    return values.reduce((a, b) => (lower ? Math.min(a, b) : Math.max(a, b)));
  }
  return global(node);
}

function evaluateColumns(inputs, ctx, kernel) {
  const views = inputs.map(v => vecOrMat(v, ctx));
  if (views.every(v => !v.mat)) return kernel(views.map(v => v.data[0]));
  const cols = Array.from({ length: ctx.N }, (_, j) => kernel(views.map(v =>
    v.mat ? v.data.map(row => row[j]) : v.data[0])));
  return Array.from({ length: ctx.T }, (_, i) => cols.map(c => c[i]));
}

function compute(root, checks, nodeIds, clean, ctx, options) {
  const maxWork = options.maxWork ?? 20_000_000;
  const maxTrace = options.maxTraceCells ?? 25_000;
  if (!Number.isSafeInteger(maxWork) || maxWork < 1 || !Number.isSafeInteger(maxTrace) || maxTrace < 0) {
    throw new OplibError('E_BAD_ARG', 'IR work and trace limits must be nonnegative safe integers, with positive maxWork');
  }
  let work = 0, traceCells = 0, traceTruncated = false;
  const trace = options.trace ? [] : null;
  const memo = new Map();
  const spend = (n = 1) => {
    work += n;
    if (work > maxWork) throw new OplibError('E_IR_LIMIT', 'expression execution work budget exceeded');
  };
  const record = trace && ((node, values, anchor, cursor) => {
    const cells = Array.isArray(values) ? values.length * (Array.isArray(values[0]) ? values[0].length : 1) : 1;
    if (traceCells + cells > maxTrace) { traceTruncated = true; return; }
    traceCells += cells;
    trace.push({ node: nodeIds.get(node) ?? null, type: node.type, op: node.op,
      ...(anchor === undefined ? {} : { anchor, cursor }), values });
  });
  const scopeAt = (inputs, start, anchor, bindings) => ({
    inputs, start, end: anchor, anchor, bindings, spend, record,
  });
  function evaluate(node) {
    if (memo.has(node)) return memo.get(node);
    const { args, op, type } = node;
    spend();
    let value;
    if (type === 'constant') value = node.value;
    else if (type === 'symbol') value = clean[node.name];
    else if (type === 'operator') value = expandedPoint(op, args.map(evaluate), ctx);
    else if (type === 'index' && op === 'row') value = Array.from({ length: ctx.T }, (_, i) => i);
    else if (type === 'shape' && op === 'align_series_pair') {
      const [a, b] = args.slice(0, 2).map(evaluate);
      if (!Array.isArray(a) || !Array.isArray(b)) throw new OplibError('E_BAD_SHAPE', 'crossing requires series');
      if (ctx.N !== 1 && isMatrix(a) !== isMatrix(b)) throw new OplibError('E_SHAPE_MISMATCH', 'crossing entity mismatch');
      value = evaluate(args[2]);
    }
    else if (type === 'history') {
      const source = evaluate(args[0]), k = evaluate(args[1]);
      const indices = op === 'calendar_month' ? calendarLagIndices(ctx.dates, k) : null;
      value = applyTS1(source, ctx, col => col.map((_, t) => col[indices ? indices[t] : t - k] ?? missing));
    } else if (type === 'window') {
      const width = evaluate(args[0]);
      const inputs = args.slice(2).map(evaluate);
      value = evaluateColumns(inputs, ctx, cols => Array.from({ length: ctx.T }, (_, t) => {
        const start = t - width + 1;
        if (start < 0) return missing;
        spend(width * cols.length);
        for (const col of cols) {
          for (let i = start; i <= t; i++) if (!Number.isFinite(col[i])) return missing;
        }
        return numOut(localValue(args[1], scopeAt(cols, start, t, { width }), t, evaluate));
      }));
    } else if (type === 'panel' && op === 'map_complete_entities') {
      const panels = args.slice(1).map(evaluate);
      if (panels.some(p => !Array.isArray(p))) throw new OplibError('E_BAD_SHAPE', 'cross-section operator requires series/panel');
      const matrix = panels.some(isMatrix) && ctx.N !== null;
      value = Array.from({ length: ctx.T }, (_, t) => {
        const rows = panels.map(p => Array.isArray(p[t]) ? p[t] : [p[t]]);
        const n = rows[0].length;
        spend(n * rows.length);
        if (rows.some(r => r.length !== n)) throw new OplibError('E_SHAPE_MISMATCH', 'cs entity mismatch');
        const indices = rows[0].flatMap((_, i) => rows.every(r => Number.isFinite(r[i])) ? [i] : []);
        const out = new Array(n).fill(missing);
        if (indices.length) {
          const valid = rows.map(r => indices.map(i => r[i]));
          const scope = scopeAt(valid, 0, indices.length - 1, { width: indices.length });
          const values = localValue(args[0], scope, 0, evaluate);
          for (let i = 0; i < indices.length; i++) out[indices[i]] = values[i];
        }
        return matrix ? out : out[0];
      });
    } else if (type === 'panel') {
      const source = evaluate(args[0]);
      if (!Array.isArray(source)) throw new OplibError('E_BAD_SHAPE', 'cross-section operator requires series/panel');
      const rows = isMatrix(source) ? source : source.map(x => [x]);
      value = rows.map(row => {
        spend(row.length);
        const valid = row.filter(Number.isFinite);
        if (!valid.length) return missing;
        return numOut(localValue(args[1], scopeAt([valid], 0, valid.length - 1, { width: valid.length }), 0, evaluate));
      });
    } else if (type === 'iteration' && op === 'signed_lag_argmax') {
      const [x, y, width, limit] = args.slice(0, 4).map(evaluate);
      value = evaluateColumns([x, y], ctx, ([a, b]) => a.map((_, t) => {
        const start = t - width + 1;
        if (start < limit || t + limit >= ctx.T) return missing;
        const left = a.slice(start, t + 1);
        spend(width);
        if (!left.every(Number.isFinite)) return missing;
        let best = null;
        // Visiting 0, -1, +1, ... makes strict improvement implement the registered tie rule.
        for (let trial = 0; trial <= 2 * limit; trial++) {
          const lag = trial === 0 ? 0 : Math.ceil(trial / 2) * (trial % 2 ? -1 : 1);
          spend(width);
          const right = b.slice(start - lag, t - lag + 1);
          if (!right.every(Number.isFinite)) continue;
          const scope = scopeAt([left, right], 0, width - 1, { width });
          const correlation = localValue(args[4], scope, width - 1, evaluate);
          scope.bindings.correlation = correlation;
          const score = localValue(args[5], scope, width - 1, evaluate);
          if (Number.isFinite(score) && (best === null || score > best.score)) best = { lag, correlation, score };
        }
        return best?.[node.output] ?? missing;
      }));
    } else if (type === 'iteration' && op === 'backward_count_while') {
      const [source, width] = args.slice(0, 2).map(evaluate);
      value = applyTS1(source, ctx, input => input.map((x, t) => {
        if (!Number.isFinite(x) || x === 0) return x;
        const start = Math.max(0, t - width + 1);
        const scope = scopeAt([input], start, t, { width });
        let count = 0;
        for (let i = t; i >= start && localValue(args[2], scope, i, evaluate) === 1; i--) count++;
        return count * localValue(args[3], scope, t, evaluate);
      }));
    } else if (type === 'recurrence' && op === 'vector_state') {
      const source = evaluate(args[0]);
      value = applyTS1(source, ctx, input => {
        let state = null;
        return input.map((x, t) => {
          if (!Number.isFinite(x)) { state = null; return missing; }
          const scope = scopeAt([input], t, t, { state });
          state = localValue(args[state === null ? 1 : 2], scope, t, evaluate);
          return numOut(state[0]);
        });
      });
    } else if (type === 'recurrence') {
      const [source, width, alpha] = args.slice(0, 3).map(evaluate);
      value = applyTS1(source, ctx, input => {
        let count = 0, state = missing;
        return input.map((x, t) => {
          if (!Number.isFinite(x)) { count = 0; state = missing; return missing; }
          count++;
          if (count < width) return missing;
          const scope = scopeAt([input], t - width + 1, t, { width, alpha, state });
          state = localValue(args[count === width ? 3 : 4], scope, t, evaluate);
          return numOut(state);
        });
      });
    } else {
      throw new OplibError('E_UNEXPANDED_OP', `cannot evaluate ${op ?? type}`);
    }
    memo.set(node, value);
    if (record && type !== 'symbol' && type !== 'constant') record(node, value);
    return value;
  }
  for (const { operator, args } of checks) validateParameters(operator, index =>
    args[index] === undefined ? undefined : evaluate(args[index]));
  const value = evaluate(root);
  return { value, work, ...(trace ? { trace, traceTruncated } : {}) };
}

export function evaluateFormulaTree(expr, columns, options = {}) {
  if (options.purpose === 'backtest' || options.decision_at != null || ['strict', 'precision'].includes(options.mode)) {
    throw new OplibError('E_USE_CERTIFICATION', 'use certified evaluation for timed or precision-checked results');
  }
  const { result, program, checks, nodeIds } = buildFormulaTree(expr, { ...options, symbols: options.symbols ?? Object.keys(columns), allowPartial: false });
  const { clean, ctx } = prepareEvaluation(columns, options);
  const { value, ...evidence } = compute(program, checks, nodeIds, clean, ctx, options);
  return { ...result, ...finalizeEvaluation(value, ctx), ...evidence, certified: false };
}
