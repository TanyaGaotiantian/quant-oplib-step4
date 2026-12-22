import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { evaluateFormula, evaluateFormulaTree, getCatalog } from '../src/index.mjs';

const definitions = new Map(getCatalog().map(x => [x.name, x]));
const request = JSON.parse(readFileSync(0, 'utf8'));
const evidence = {};
function compare(actual, expected) {
  if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual));
    assert.equal(actual.length, expected.length);
    for (let i = 0; i < expected.length; i++) compare(actual[i], expected[i]);
  } else if (!Number.isFinite(expected)) {
    assert.ok(Number.isNaN(actual));
  } else {
    assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= 1e-12 + 1e-10 * Math.abs(expected),
      `expanded ${actual}, candidate ${expected}`);
  }
}
for (const { data, dates, expressions } of request) {
  for (const expression of expressions) {
    const name = expression.split('(')[0];
    if (definitions.get(name)?.expansionRule.status !== 'complete') continue;
    try {
      const expected = evaluateFormula(expression, data, { dates });
      const actual = evaluateFormulaTree(expression, data, { dates });
      compare(actual.values, expected.values);
      evidence[name] = { expression, status: 'PASS', nodes: actual.nodes };
    } catch (error) {
      evidence[name] = { expression, status: 'FAIL', reason: error.message };
    }
  }
}
process.stdout.write(JSON.stringify(evidence) + '\n');
