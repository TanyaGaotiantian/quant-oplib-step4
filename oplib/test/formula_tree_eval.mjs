// Verify unified formula-tree lowering + our own tree evaluator against the full DSL
// evaluator: pointwise operators lower to the ten pointwise generators; registered
// stateful/memory/panel operators remain base-operator nodes.
import assert from 'node:assert/strict';
import { evaluateFormula, generateFormulaTree, evaluateFormulaTree } from '../src/index.mjs';
import { PRIMITIVE_SET } from '../src/minimal-basis.mjs';

const x = [-2, -1, 0, 1, 2, 3];
const y = [4, 3, 2, 1, 0, -1];
const data = { x, y };
const close = [1, 2, 3, 4, 5];
const eq = (a, b, msg = '') => {
  assert.equal(a.length, b.length, msg + ' length');
  for (let i = 0; i < a.length; i++) {
    const an = a[i] === null ? NaN : a[i], bn = b[i] === null ? NaN : b[i];
    if (Number.isNaN(an) || Number.isNaN(bn)) assert.ok(Number.isNaN(an) && Number.isNaN(bn), `${msg} NaN pattern at ${i}: ${an} vs ${bn}`);
    else assert.ok(Math.abs(an - bn) <= 1e-12 * Math.max(1, Math.abs(bn)), `${msg} at ${i}: ${an} vs ${bn}`);
  }
};

const cases = [
  'x + y', 'x - y', 'x * y', 'x / y', 'ifelse(x > 0, x, 0 - x)', 'abs(x)', 'min(x, y)', 'max(x, y)',
  'relu(x)', 'sign(x)', 'threshold(x, 0)', 'x < y', 'x >= y', 'x == y', 'x != y',
  'and(x > 0, y > 0)', 'or(x > 0, y > 0)', 'not(x > 0)', 'x > 0 ? exp(x) : log(1 + y)',
  'ifelse(x < 0, 0 - x, log(1 + x))', 'log(x)', 'div(x, y)',
];
for (const expr of cases) {
  const gen = generateFormulaTree(expr, { symbols: ['x', 'y'] });
  const a = evaluateFormula(expr, data).values;
  const b = evaluateFormulaTree(gen, data).values;
  eq(a, b, expr);
}
// Branch-J generator-only sin/cos (not registered in the financial DSL)
{
  const g = generateFormulaTree('sin(x) + cos(y)', { symbols: ['x', 'y'] });
  const out = evaluateFormulaTree(g, data).values;
  for (let i = 0; i < x.length; i++) assert.ok(Math.abs(out[i] - (Math.sin(x[i]) + Math.cos(y[i]))) < 1e-12);
}
// Branch-J generator aliases (ln/if) evaluate to the same values as DSL log/ifelse.
{
  const data2 = { x: [0, 1, 2, 3], y: [1, 1, 1, 1] };
  const g1 = generateFormulaTree('ln(1 + x)', { symbols: ['x'] });
  eq(evaluateFormula('log(1 + x)', data2).values, evaluateFormulaTree(g1, data2).values, 'ln alias');
  const g2 = generateFormulaTree('if(x < 2, x, y)', { symbols: ['x', 'y'] });
  eq(evaluateFormula('ifelse(x < 2, x, y)', data2).values, evaluateFormulaTree(g2, data2).values, 'if alias');
}
// NaN propagation: null/undefined -> NaN; invalid log domain -> NaN
const nanData = { x: [null, -1, 0, 1], y: [1, 2, 0, 4] };
for (const expr of ['log(x)', 'x / y', 'abs(x)', 'threshold(x, 0)']) {
  const gen = generateFormulaTree(expr, { symbols: ['x', 'y'] });
  eq(evaluateFormula(expr, nanData).values, evaluateFormulaTree(gen, nanData).values, 'NaN ' + expr);
}
// Matrix broadcasting / if ternary shape
const genIf = generateFormulaTree('if(x > 0, x, 0 - x)', { symbols: ['x'] });
eq(evaluateFormula('ifelse(x > 0, x, 0 - x)', { x: [-2, 0, 3] }).values,
   evaluateFormulaTree(genIf, { x: [-2, 0, 3] }).values, 'ternary');

// Fusion v2: registered stateful/memory operators are kept as base-operator nodes;
// pointwise operators are still lowered to the ten pointwise generators.
const T = 60;
const series = Array.from({ length: T }, (_, i) => 10 + Math.sin(i / 4) * 0.7 + 0.03 * i + ((i * 17) % 5 - 2) * 0.01);
const memData = { x: series, close: series.map(v => v + 0.05), open: series, high: series.map(v => v + 0.1), low: series.map(v => v - 0.1), volume: series.map((_, i) => 1000 + i * 3), oi: series.map((_, i) => 2000 + (i % 7)) };
const memCases = [
  'diff(x, 1)', 'ts_mean(x, 5)', 'sma(x, 5)', 'x ^ 2', 'pow(x, 2)', 'sqrt(x)', 'log1p(x)',
  'threshold(diff(x, 1), 0)', 'ts_cv(log1p(ts_zscore(ts_direction_consistency(x, 5), 5)), 5)',
  'rolling_corr(x, close, 5)', 'rsi(close, 5)', 'macd_hist(close, 3, 6, 3)',
];
for (const expr of memCases) {
  const gen = generateFormulaTree(expr, { symbols: Object.keys(memData) });
  const a = evaluateFormula(expr, memData).values;
  const b = evaluateFormulaTree(gen, memData).values;
  eq(a, b, 'memory ' + expr);
}
// I039-style formula: threshold expands to 0 < diff; diff stays a memory base operator.
const i039 = generateFormulaTree('threshold(diff(x, 1), 0)', { symbols: ['x'] });
assert.equal(i039.tree.op, '<');
assert.ok(i039.functions.includes('lag'));
assert.ok(!i039.functions.includes('diff'));
assert.ok(!i039.functions.includes('threshold'));
// Unknown functions are still rejected; unknown bad ops are rejected.
assert.throws(() => generateFormulaTree('not_a_real_op(x)'), { code: 'E_UNKNOWN_FUNCTION' });
assert.throws(() => generateFormulaTree('sma(x, 5)', { symbols: ['x'], allowedWindows: [10, 20] }), { code: 'E_WINDOW_NOT_ALLOWED' });
// Every emitted tree node must be one of the frozen minimal-basis primitives.
function assertPrimitives(node) {
  if (node.type !== 'operator') return;
  assert.ok(PRIMITIVE_SET.has(node.op), `non-primitive tree node: ${node.op}`);
  for (const a of node.args) assertPrimitives(a);
}
for (const expr of ['threshold(diff(x, 1), 0)', 'ts_cv(log1p(ts_zscore(ts_direction_consistency(x, 5), 5)), 5)', 'sma(x, 5)', 'rsi(close, 5)', 'pca_score(10, close, x)']) {
  const g = generateFormulaTree(expr, { symbols: ['x', 'close'] });
  assertPrimitives(g.tree);
}
console.log('formula_tree_eval: PASS');
