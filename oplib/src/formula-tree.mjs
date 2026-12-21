import { parseFormula } from './ast.mjs';
import { OplibError } from './errors.mjs';
import { OPS } from './ops/registry.mjs';

const GENERATORS = new Map([
  ['+', 2], ['-', 2], ['*', 2], ['/', 2], ['exp', 1], ['ln', 1],
  ['if', 3], ['<', 2], ['sin', 1], ['cos', 1],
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
const COMPOSITIONS = new Map([
  ['>', [2, (a, b) => less(b, a)]],
  ['>=', [2, (a, b) => invert(less(a, b))]],
  ['<=', [2, (a, b) => invert(less(b, a))]],
  ['==', [2, (a, b) => invert(unequal(a, b))]],
  ['!=', [2, unequal]],
  ['not', [1, invert]],
  ['and', [2, (a, b) => operation('*', truth(a), truth(b))]],
  ['or', [2, (a, b) => truth(operation('+', truth(a), truth(b)))]],
  ['abs', [1, x => select(less(x, zero), negate(x), x)]],
  ['min', [2, (a, b) => select(less(a, b), a, b)]],
  ['max', [2, (a, b) => select(less(a, b), b, a)]],
  ['relu', [1, x => select(less(x, zero), zero, x)]],
  ['sign', [1, x => operation('-', less(zero, x), less(x, zero))]],
  ['threshold', [2, (x, boundary) => less(boundary, x)]],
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
    return operation(op, ...children);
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
    return { type: 'operator', op: node.op, args: node.args.map(arg => toTree(arg, depth + 1)) };
  }

  const tree = toTree(expanded, 0);
  return { expr, tree, symbols: [...usedSymbols], functions: [...functions], nodes: expanded.size };
}
