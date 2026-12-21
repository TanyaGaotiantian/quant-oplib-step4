import { parseFormula } from './ast.mjs';
import { OplibError } from './errors.mjs';
import { OPS } from './ops/registry.mjs';
import { PRIMITIVE_SET } from './minimal-basis.mjs';

const GENERATORS = new Map([
  ['+', 2], ['-', 2], ['*', 2], ['/', 2], ['exp', 1], ['ln', 1], ['log1p', 1], ['pow', 2], ['round', 2],
  ['if', 3], ['<', 2], ['sin', 1], ['cos', 1], ['floor', 1], ['isnan', 1],
]);
const ALIASES = new Map([
  ['log', 'ln'], ['ifelse', 'if'], ['lt', '<'], ['div', '/'], ['safe_div', '/'],
  ['gt', '>'], ['ge', '>='], ['le', '<='], ['eq', '=='], ['ne', '!='], ['^', 'pow'],
]);
const MAX_NODES = 10000;
const MAX_DEPTH = 256;

function operation(op, ...args) {
  const size = 1 + args.reduce((sum, arg) => sum + arg.size, 0);
  if (size > MAX_NODES) throw new OplibError('E_TREE_LIMIT', `formula tree exceeds ${MAX_NODES} nodes`);
  return { type: 'operator', op, args, size };
}

const constant = value => ({ type: 'constant', value, size: 1 });
const less = (a, b) => operation('<', a, b);
const select = (condition, yes, no) => operation('if', condition, yes, no);
const zero = constant(0);
const one = constant(1);
const negate = x => operation('-', zero, x);
const invert = x => select(x, zero, one);
const truth = x => select(x, one, zero);
const unequal = (a, b) => operation('+', less(a, b), less(b, a));

// These definitions apply pointwise. Each expansion builds only generator nodes.
const num = value => constant(value);
const add = (a, b) => operation('+', a, b);
const sub = (a, b) => operation('-', a, b);
const mul = (a, b) => operation('*', a, b);
const div = (a, b) => operation('/', a, b);
const ex = x => operation('exp', x);
const ln = x => operation('ln', x);
const pw = (x, y) => operation('pow', x, y);
const isnan = x => operation('isnan', x);
const sqrt = x => pw(x, num(0.5));
const sign = x => operation('-', less(zero, x), less(x, zero));
const ab = x => select(less(x, zero), negate(x), x);
const mn = (a, b) => select(less(a, b), a, b);
const mx = (a, b) => select(less(a, b), b, a);
const COMPOSITIONS = new Map([
  ['>', [2, (a, b) => less(b, a)]],
  ['>=', [2, (a, b) => invert(less(a, b))]],
  ['<=', [2, (a, b) => invert(less(b, a))]],
  ['==', [2, (a, b) => invert(unequal(a, b))]],
  ['!=', [2, unequal]],
  ['not', [1, invert]],
  ['and', [2, (a, b) => mul(truth(a), truth(b))]],
  ['or', [2, (a, b) => truth(add(truth(a), truth(b)))]],
  ['abs', [1, x => select(less(x, zero), negate(x), x)]],
  ['min', [2, (a, b) => select(less(a, b), a, b)]],
  ['max', [2, (a, b) => select(less(a, b), b, a)]],
  ['relu', [1, x => select(less(x, zero), zero, x)]],
  ['sign', [1, sign]],
  ['threshold', [2, (x, boundary) => less(boundary, x)]],
  ['ceil', [1, x => negate(operation('floor', negate(x)))]],
  ['log10', [1, x => div(ln(x), num(Math.LN10))]],
  ['log2', [1, x => div(ln(x), num(Math.LN2))]],
  ['sqrt', [1, sqrt]],
  ['cbrt', [1, x => select(less(x, zero), negate(pw(negate(x), num(1 / 3))), pw(x, num(1 / 3)))]],
  ['tanh', [1, x => select(less(num(20), x), one, select(less(x, num(-20)), num(-1), (() => { const e = ex(mul(num(2), x)); return div(sub(e, one), add(e, one)); })()))]],
  ['sinh', [1, x => div(sub(ex(x), ex(negate(x))), num(2))]],
  ['cosh', [1, x => div(add(ex(x), ex(negate(x))), num(2))]],
  ['sigmoid', [1, x => select(less(x, zero), div(ex(x), add(one, ex(x))), div(one, add(one, ex(negate(x)))))]],
  ['softplus', [1, x => select(less(num(30), x), x, select(less(x, num(-30)), ex(x), operation('log1p', ex(x))))]],
  ['clip', [3, (x, lo, hi) => mn(hi, mx(lo, x))]],
  ['isfinite', [1, x => select(isnan(x), zero, one)]],
  ['sign_amplitude', [2, (x, p) => mul(sign(x), pw(ab(x), p))]],
  ['div', [2, div]], ['safe_div', [2, div]],
]);

function checkDepth(depth) {
  if (depth > MAX_DEPTH) throw new OplibError('E_TREE_LIMIT', `formula tree exceeds depth ${MAX_DEPTH}`);
}

function lower(node, symbols, depth, allowedWindows) {
  checkDepth(depth);
  switch (node.type) {
    case 'ConstantNode':
      if (!Number.isFinite(node.value)) throw new OplibError('E_BAD_CONSTANT', 'only finite numeric constants are allowed');
      return constant(node.value);
    case 'SymbolNode':
      if (symbols && !symbols.has(node.name)) throw new OplibError('E_UNKNOWN_SYMBOL', `unknown symbol "${node.name}"`);
      return { type: 'symbol', name: node.name, size: 1 };
    case 'ParenthesisNode':
      return lower(node.content, symbols, depth + 1, allowedWindows);
    case 'ConditionalNode':
      return select(...[node.condition, node.trueExpr, node.falseExpr].map(arg => lower(arg, symbols, depth + 1, allowedWindows)));
    case 'OperatorNode':
      if (node.fn === 'unaryMinus' || node.fn === 'unaryPlus') {
        const arg = lower(node.args[0], symbols, depth + 1, allowedWindows);
        return node.fn === 'unaryMinus' ? negate(arg) : arg;
      }
      return lowerCall(node.op, node.args, symbols, depth, false, allowedWindows);
    case 'FunctionNode':
      if (node.fn.type !== 'SymbolNode') throw new OplibError('E_FORBIDDEN_NODE', 'function calls require a bare function name');
      return lowerCall(node.fn.name, node.args, symbols, depth, true, allowedWindows);
    default:
      throw new OplibError('E_FORBIDDEN_NODE', `AST node type ${node.type} is not allowed in a formula tree`);
  }
}

function lowerCall(name, args, symbols, depth, isFunction, allowedWindows) {
  const op = ALIASES.get(name) ?? name;
  // Optional-argument primitives/macros expanded before generic arity handling.
  if (op === 'round') {
    if (args.length < 1 || args.length > 2) throw new OplibError('E_ARITY', `round expects 1-2 args, got ${args.length}`);
    const x = lower(args[0], symbols, depth + 1, allowedWindows);
    const n = args.length === 2 ? lower(args[1], symbols, depth + 1, allowedWindows) : zero;
    return operation('round', x, n);
  }
  if (op === 'nan_to_num') {
    if (args.length < 1 || args.length > 2) throw new OplibError('E_ARITY', `nan_to_num expects 1-2 args, got ${args.length}`);
    const x = lower(args[0], symbols, depth + 1, allowedWindows);
    const v = args.length === 2 ? lower(args[1], symbols, depth + 1, allowedWindows) : zero;
    return select(isnan(x), v, x);
  }
  const expansion = COMPOSITIONS.get(op);
  const arity = GENERATORS.get(op) ?? expansion?.[0];
  if (arity === undefined) {
    if (!OPS.has(op)) {
      if (isFunction) throw new OplibError('E_UNKNOWN_FUNCTION', `unknown function "${name}"`);
      throw new OplibError('E_UNEXPANDED_OP', `operator "${name}" has no generator expansion`);
    }
    // Registered library operator: keep it as a memory/stateful/panel base-operator node.
    const def = OPS.get(op);
    const n = args.length;
    if (def.minArgs !== null && n < def.minArgs) throw new OplibError('E_ARITY', `${name} expects at least ${def.minArgs} args, got ${n}`);
    if (def.maxArgs !== null && n > def.maxArgs) throw new OplibError('E_ARITY', `${name} expects at most ${def.maxArgs} args, got ${n}`);
    for (const wi of def.windowArgs || []) {
      if (wi >= n) continue;
      const arg = args[wi];
      if (arg.type !== 'ConstantNode' || typeof arg.value !== 'number') {
        throw new OplibError('E_WINDOW_NOT_CONSTANT', `${name} argument #${wi + 1} is a window and must be a numeric literal`);
      }
      if (allowedWindows && allowedWindows.length && !allowedWindows.includes(arg.value)) {
        throw new OplibError('E_WINDOW_NOT_ALLOWED', `${name} window ${arg.value} is not in allowed set ${JSON.stringify(allowedWindows)}`);
      }
    }
    for (const la of def.lagArgs || []) {
      if (la >= n) continue;
      const arg = args[la];
      if (arg.type !== 'ConstantNode' || !Number.isInteger(arg.value) || arg.value < 0) {
        throw new OplibError('E_BAD_LAG', `${name} argument #${la + 1} must be a non-negative integer literal`);
      }
    }
    const children = args.map(arg => lower(arg, symbols, depth + 1, allowedWindows));
    if (def.category === 'base') throw new OplibError('E_UNEXPANDED_OP', `base operator "${name}" has no minimal-basis expansion`);
    // Memory / panel primitives and control-layer apply nodes.
    const rule = op;
    if (op === 'delay') return operation('lag', ...children);
    if (op === 'cal_lag') return operation('cal_lag', ...children);
    if (op === 'ts_sum') return operation('roll_sum', ...children);
    if (op === 'ts_quantile') return operation('roll_quantile', ...children);
    if (op === 'ts_rank' || op === 'ts_percentile') return operation('roll_rank', ...children);
    if (op === 'ts_variance' || op === 'ts_var') return operation('roll_var', ...children);
    if (op === 'rolling_cov') return operation('roll_cov', ...children);
    if (op === 'ema') return operation('rec_ema', ...children);
    // Simple time macros expressed through primitives.
    const child = i => children[i];
    const lag1 = child(0);
    const lagk = children.length > 1 ? child(1) : one;
    if (op === 'diff') return sub(child(0), operation('lag', child(0), lagk));
    if (op === 'pct_change' || op === 'roc' || op === 'returns' || op === 'total_return') return sub(div(child(0), operation('lag', child(0), lagk)), one);
    if (op === 'diff2') return sub(sub(child(0), operation('lag', child(0), lagk)), operation('lag', sub(child(0), operation('lag', child(0), lagk)), lagk));
    if (op === 'yoy') return sub(div(child(0), operation('lag', child(0), num(12))), one);
    if (op === 'yoy_of_yoy') { const y = sub(div(child(0), operation('lag', child(0), num(12))), one); return sub(div(y, operation('lag', y, num(12))), one); }
    if (op === 'sma' || op === 'ts_mean') return div(operation('roll_sum', child(0), child(1)), child(1));
    if (op === 'ts_min') return operation('roll_quantile', child(0), child(1), num(0));
    if (op === 'ts_max') return operation('roll_quantile', child(0), child(1), num(1));
    if (op === 'ts_median') return operation('roll_quantile', child(0), child(1), num(0.5));
    if (op === 'ts_range') return sub(operation('roll_quantile', child(0), child(1), num(1)), operation('roll_quantile', child(0), child(1), num(0)));
    if (op === 'ts_zscore') {
      const m = div(operation('roll_sum', child(0), child(1)), child(1));
      const s = sqrt(operation('roll_var', child(0), child(1)));
      return div(sub(child(0), m), s);
    }
    if (op === 'ts_cv') {
      const m = div(operation('roll_sum', child(0), child(1)), child(1));
      const s = sqrt(operation('roll_var', child(0), child(1)));
      return div(s, ab(m));
    }
    if (op === 'ts_deviation') { const m = div(operation('roll_sum', child(0), child(1)), child(1)); return sub(child(0), m); }
    if (op === 'ts_deviation_pct') { const m = div(operation('roll_sum', child(0), child(1)), child(1)); return sub(div(child(0), m), one); }
    if (op === 'ts_range_position') {
      const lo = operation('roll_quantile', child(0), child(1), num(0)); const hi = operation('roll_quantile', child(0), child(1), num(1));
      return select(invert(unequal(hi, lo)), num(0.5), div(sub(child(0), lo), sub(hi, lo)));
    }
    if (op === 'ts_dist_high_pct') { const hi = operation('roll_quantile', child(0), child(1), num(1)); return sub(div(child(0), hi), one); }
    if (op === 'ts_dist_low_pct') { const lo = operation('roll_quantile', child(0), child(1), num(0)); return sub(div(child(0), lo), one); }
    if (op === 'ma_diff') return sub(div(operation('roll_sum', child(0), child(1)), child(1)), div(operation('roll_sum', child(0), child(2)), child(2)));
    if (op === 'ma_ratio') return div(div(operation('roll_sum', child(0), child(1)), child(1)), div(operation('roll_sum', child(0), child(2)), child(2)));
    if (op === 'oi_change') return sub(child(0), operation('lag', child(0), children.length > 1 ? child(1) : one));
    if (op === 'oi_pct_change') return sub(div(child(0), operation('lag', child(0), children.length > 1 ? child(1) : one)), one);
    // Control-layer primitive with explicit rule parameter.
    const STATE = new Set(['ema_halflife','wma','rsi','rsi_sma','macd_line','macd_signal','macd_hist','adx','plus_di','minus_di','trix','tsi','atr','atr_sma','ts_kalman','ts_holt','ts_hp_trend','ts_hp_cycle','vol_squeeze']);
    const LINEAR = new Set(['ts_slope','ts_slope_pct','ts_r2','ts_trend','ts_cycle','ts_residual','rolling_beta','rolling_alpha','rolling_resid','rolling_rank_corr','orthogonality_resid','pca_score','cs_resid','cs_resid2','cs_rank_corr']);
    const SPECIAL = new Set(['norm_ppf','norm_cdf','probit','normal_score','lead_lag_best_lag','lead_lag_best_corr']);
    let control = 'window_apply';
    if (STATE.has(op)) control = 'state_apply';
    else if (LINEAR.has(op)) control = 'linear_apply';
    else if (SPECIAL.has(op) || def.category === 'distribution' || def.category === 'scale' || def.category === 'combine' || def.category === 'cross_section') control = 'panel_apply';
    if (SPECIAL.has(op)) control = 'special_apply';
    const size = 1 + children.reduce((sum, arg) => sum + arg.size, 0);
    if (size > MAX_NODES) throw new OplibError('E_TREE_LIMIT', `formula tree exceeds ${MAX_NODES} nodes`);
    return { type: 'operator', op: control, rule: op, args: children, size };
  }
  if (args.length !== arity) throw new OplibError('E_ARITY', `${name} expects ${arity} args, got ${args.length}`);
  const children = args.map(arg => lower(arg, symbols, depth + 1, allowedWindows));
  return expansion ? expansion[1](...children) : operation(op, ...children);
}

export function generateFormulaTree(expr, { symbols, allowedWindows } = {}) {
  const expanded = lower(parseFormula(expr), symbols == null ? null : new Set(symbols), 0, allowedWindows);
  const usedSymbols = new Set();
  const functions = new Set();

  // Copy each occurrence so even repeated operands are separate nodes in the tree.
  function toTree(node, depth) {
    checkDepth(depth);
    if (node.type === 'constant') return { type: 'constant', value: node.value };
    if (node.type === 'symbol') {
      usedSymbols.add(node.name);
      return { type: 'symbol', name: node.name };
    }
    functions.add(node.op);
    const out = { type: 'operator', op: node.op, args: node.args.map(arg => toTree(arg, depth + 1)) };
    if (node.rule) out.rule = node.rule;
    return out;
  }

  const tree = toTree(expanded, 0);
  return { expr, tree, symbols: [...usedSymbols], functions: [...functions], nodes: expanded.size };
}
