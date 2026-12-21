// Verify generator-tree lowering + our own generator-tree evaluator against the
// full DSL evaluator on pointwise expressions, and document the E_UNEXPANDED_OP
// boundary for stateful/time-series operators.
import assert from 'node:assert/strict';
import { evaluateFormula, generateFormulaTree, evaluateFormulaTree } from '../src/index.mjs';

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

// Branch-J generator tree is intentionally pointwise: stateful/time-series operands are rejected.
for (const expr of ['ts_mean(x, 20)', 'diff(x, 1)', 'sma(x, 20)', 'x ^ 2']) {
  assert.throws(() => generateFormulaTree(expr, { symbols: ['x'] }), { code: 'E_UNEXPANDED_OP' }, expr);
}
// The full DSL engine still computes those formulas (using our registered operators).
const ts = evaluateFormula('diff(x, 1)', { x: [-2, -1, 0, 1, 2] }).values;
assert.deepEqual(ts.map(v => (Number.isNaN(v) ? null : v)), [null, 1, 1, 1, 1]);
const thr = evaluateFormula('threshold(diff(x, 1), 0)', { x: [-2, -1, 0, 1, 2] }).values;
assert.deepEqual(thr.map(v => (Number.isNaN(v) ? null : v)), [null, 1, 1, 1, 1]);
console.log('formula_tree_eval: PASS');
