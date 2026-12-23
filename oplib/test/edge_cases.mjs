import assert from 'node:assert/strict';
import { evaluateFormula, validateFormula, generateFormulaTree, OPS } from '../src/index.mjs';

let passed = 0, failed = 0;
function test(name, fn) {
  try { fn(); passed++; }
  catch (e) { failed++; console.error('FAIL:', name, '->', e.message); }
}
const isnan = (x) => Number.isNaN(x);
const close = (a, b, eps = 1e-12) => assert.ok(Math.abs(a - b) <= eps, `${a} !~ ${b}`);
const allNaN = (arr) => assert.ok(Array.isArray(arr) && arr.every(isnan), `expected all NaN, got ${JSON.stringify(arr).slice(0,200)}`);

// warmup and NaN strict propagation
test('rolling warmup all NaN', () => {
  const r = evaluateFormula('sma(x, 5)', { x: [1, 2, 3] }).values;
  allNaN(r);
});
test('rolling NaN in window propagates and recovers after leaving window', () => {
  const x = [1, 2, NaN, 4, 5, 6, 7, 8];
  const r = evaluateFormula('sma(x, 3)', { x }).values;
  assert.ok(isnan(r[1]));
  assert.ok(isnan(r[2]) && isnan(r[3]) && isnan(r[4]));
  close(r[5], (4 + 5 + 6) / 3);
});
test('row lags and windows count observations on irregular dates', () => {
  const x = [10, 12, 11, 15];
  const dates = ['2024-01-02', '2024-01-08', '2024-01-15', '2024-02-01'];
  assert.deepEqual(evaluateFormula('delay(x,1)', { x }, { dates }).values, [NaN, 10, 12, 11]);
  assert.deepEqual(evaluateFormula('ts_sum(x,2)', { x }, { dates }).values, [NaN, 22, 23, 26]);
  assert.deepEqual(evaluateFormula('diff(x,1)', { x }, { dates }).values, [NaN, 2, -1, 4]);
});
test('ema reseeds each finite segment independently per column', () => {
  const x = [[NaN, 10], [2, 12], [4, NaN], [6, 20], [NaN, 24], [8, 28], [12, 32]];
  assert.deepEqual(evaluateFormula('ema(x,2)', { x }).values,
    [[NaN, NaN], [NaN, 11], [3, NaN], [5, NaN], [NaN, 22], [NaN, 26], [10, 30]]);
  assert.deepEqual(evaluateFormula('ema(x,1)', { x }).values, x);
});
test('recursive smoothers and cascades warm up again without bridging gaps', () => {
  const x = [NaN, 1, 2, 3, 4, NaN, 10, 9, 8, 7];
  const run = expr => evaluateFormula(expr, { x }).values;
  assert.deepEqual(run('ewma(x,0.5)'), [NaN, 1, 1.5, 2.25, 3.125, NaN, 10, 9.5, 8.75, 7.875]);
  assert.deepEqual(run('ema_halflife(x,1)'), run('ewma(x,0.5)'));
  assert.deepEqual(run('rsi(x,2)'), [NaN, NaN, NaN, 100, 100, NaN, NaN, NaN, 0, 0]);
  assert.deepEqual(run('macd_signal(x,1,2,2)'), [NaN, NaN, NaN, 0.5, 0.5, NaN, NaN, NaN, -0.5, -0.5]);
  assert.deepEqual(run('ts_kalman(x,1,1)').slice(5, 8), [NaN, 10, 9.5]);
  assert.deepEqual(run('ts_holt(x,0.5,0.5)'), x);
});
test('rolling covariance passes explicit ddof alongside its context', () => {
  const x = [10, 12, 11], y = [1, 2, 3];
  const run = expr => evaluateFormula(expr, { x, y }).values;
  assert.deepEqual(run('rolling_cov(x,y,3)'), [NaN, NaN, 0.5]);
  assert.deepEqual(run('rolling_cov(x,y,3,1)'), [NaN, NaN, 0.5]);
  assert.deepEqual(run('rolling_cov(x,y,3,0)'), [NaN, NaN, 1 / 3]);
  assert.deepEqual(run('rolling_cov(x,5,3,0)'), [NaN, NaN, 0]);
  assert.deepEqual(run('rolling_cov(x,y,1,0)'), [0, 0, 0]);
  assert.deepEqual(run('rolling_cov(x,y,1)'), [NaN, NaN, NaN]);
  assert.throws(() => run('rolling_cov(x,y,3,2)'), { code: 'E_BAD_ARG' });
  const panel = [[10, 2], [12, 4], [11, 6]];
  assert.deepEqual(evaluateFormula('rolling_cov(x,y,3,0)', { x: panel, y }).values,
    [[NaN, NaN], [NaN, NaN], [1 / 3, 4 / 3]]);
});
test('calendar lag preserves calendar month-end and uses the last prior observation', () => {
  const dates = ['2024-01-28', '2024-01-30', '2024-01-31', '2024-02-28', '2024-02-29', '2024-03-31'];
  const x = [10, 12, 15, 20, 30, 60];
  const run = (expr, values = x, axis = dates) => evaluateFormula(expr, { x: values }, { dates: axis }).values;
  assert.deepEqual(run('cal_lag(x,1)'), [NaN, NaN, NaN, 10, 15, 30]);
  assert.deepEqual(run('cal_diff(x,1)'), [NaN, NaN, NaN, 10, 15, 30]);
  assert.deepEqual(run('cal_pct_change(x,1)'), [NaN, NaN, NaN, 1, 1, 1]);
  assert.deepEqual(run('cal_lag(x,1)', [10, 20], ['2023-01-30', '2023-02-28']), [NaN, 10]);
  assert.deepEqual(run('cal_lag(x,1)', [10, NaN, 20], ['2023-01-30', '2023-01-31', '2023-02-28']), [NaN, NaN, NaN]);
  assert.deepEqual(run('cal_yoy(x,12)', [10, 20], ['2024-02-29', '2025-02-28']), [NaN, 1]);
  assert.throws(() => run('cal_lag(x,1)', [10, 20], ['2023-01-30', '2023-02-29']), { code: 'E_BAD_DATA' });
  assert.throws(() => run('cal_lag(x,1)', [10, 20], ['2023-02-28', '2023-01-30']), { code: 'E_BAD_DATA' });
});
test('division by zero -> NaN, not Infinity', () => {
  const r = evaluateFormula('x / y', { x: [1, 2, 3], y: [0, 1, 0] }).values;
  assert.ok(isnan(r[0])); close(r[1], 2); assert.ok(isnan(r[2]));
});
test('log domain returns NaN not complex', () => {
  const r = evaluateFormula('log(x)', { x: [-1, 0, 1, Math.E] }).values;
  assert.ok(isnan(r[0]) && isnan(r[1])); close(r[2], 0); close(r[3], 1);
});
test('sqrt negative NaN', () => {
  const r = evaluateFormula('sqrt(x)', { x: [-4, 0, 4] }).values;
  assert.ok(isnan(r[0])); close(r[1], 0); close(r[2], 2);
});
test('pow negative fractional NaN', () => {
  const r = evaluateFormula('x ^ 0.5', { x: [-4, 0, 4] }).values;
  assert.ok(isnan(r[0])); close(r[1], 0); close(r[2], 2);
});
test('constant series std=0, zscore NaN, rank=0.5, range_position=0.5, R2=0, slope=0', () => {
  const x = new Array(20).fill(5);
  assert.ok(isnan(evaluateFormula('ts_zscore(x, 5)', { x }).values[10]));
  close(evaluateFormula('ts_rank(x, 5)', { x }).values[10], 0.5);
  close(evaluateFormula('ts_range_position(x, 5)', { x }).values[10], 0.5);
  close(evaluateFormula('ts_r2(x, 5)', { x }).values[10], 0);
  close(evaluateFormula('ts_slope(x, 5)', { x }).values[10], 0);
  close(evaluateFormula('ts_std(x, 5)', { x }).values[10], 0);
  close(evaluateFormula('ts_cv(x, 5)', { x }).values[10], 0);
});
test('ts_rank ties average', () => {
  const x = [1, 1, 1, 1, 1];
  close(evaluateFormula('ts_rank(x, 5)', { x }).values[4], 0.5);
  const y = [1, 2, 2, 3, 2];  // current 2; less=1 eq=3 -> (1+1.5)/5=0.5
  close(evaluateFormula('ts_rank(y, 5)', { y }).values[4], 0.5);
});
test('ts_quantile linear interpolation matches manual', () => {
  const r = evaluateFormula('ts_quantile(x, 5, 0.25)', { x: [1, 2, 3, 4, 5] }).values[4];
  close(r, 2);
});
test('ts_bin ties and flat window', () => {
  const flat = evaluateFormula('ts_bin(x, 5, 4)', { x: [2, 2, 2, 2, 2] }).values[4];
  assert.equal(flat, 0);
});
test('winsorize flat window returns constant', () => {
  const r = evaluateFormula('winsorize_ts(x, 0.1, 0.9, 5)', { x: [5, 5, 5, 5, 5, 9] }).values;
  close(r[4], 5);
  // at t=5 window [5,5,5,5,9], q90 linear = 5 + 0.6*4 = 7.4 -> clipped
  close(r[5], 7.4);
});
test('rsi flat series = 50, all up = 100, all down = 0', () => {
  const flat = evaluateFormula('rsi(x, 5)', { x: new Array(20).fill(3) }).values;
  close(flat[10], 50);
  const up = evaluateFormula('rsi(x, 5)', { x: Array.from({length: 20}, (_, i) => i + 1) }).values;
  close(up[10], 100);
  const dn = evaluateFormula('rsi(x, 5)', { x: Array.from({length: 20}, (_, i) => 20 - i) }).values;
  close(dn[10], 0);
});
test('cmo flat = 0', () => {
  close(evaluateFormula('cmo(x, 5)', { x: new Array(20).fill(3) }).values[10], 0);
});
test('atr zero range = 0', () => {
  const x = new Array(20).fill(10);
  close(evaluateFormula('atr(high, low, close, 5)', { high: x, low: x, close: x }).values[10], 0);
  close(evaluateFormula('stoch_k(high, low, close, 5)', { high: x, low: x, close: x }).values[10], 50);
  close(evaluateFormula('williams_r(high, low, close, 5)', { high: x, low: x, close: x }).values[10], -50);
  close(evaluateFormula('cci(high, low, close, 5)', { high: x, low: x, close: x }).values[10], 0);
});
test('rolling_corr constant = NaN', () => {
  const x = new Array(20).fill(1);
  const y = Array.from({length: 20}, (_, i) => i);
  allNaN(evaluateFormula('rolling_corr(x, y, 5)', { x, y }).values.slice(0, 10));
});
test('cal_lag with month-end clamping', () => {
  const dates = ['2024-01-31', '2024-02-01', '2024-02-29', '2024-03-01', '2024-03-31'];
  const x = [10, 20, 30, 40, 50];
  const r = evaluateFormula('cal_lag(x, 1)', { x }, { dates }).values;
  assert.ok(isnan(r[0]));
  // 2024-02-01 -> 2024-01-01 -> no date <= -> NaN
  assert.ok(isnan(r[1]));
  // 2024-02-29 -> 2024-01-31 => 10
  close(r[2], 10);
  // 2024-03-01 -> 2024-02-01 => 20
  close(r[3], 20);
  // 2024-03-31 -> 2024-02-29 => 30
  close(r[4], 30);
});
test('AST rejects assignment, blocks, unknown functions, unknown symbols, strings, arrays', () => {
  for (const bad of ['x = 1', 'a = x; a + 1', 'foo(x)', 'sma(y, 5)', 'sma(x, 5) + true', '"abc"', '[x, 1]', 'x[0]', 'sma(x, "5")']) {
    assert.throws(() => validateFormula(bad, { symbols: ['x'], allowedWindows: [5] }), (e) => e.code && e.code.startsWith('E_'), bad);
  }
});
test('window validation', () => {
  assert.throws(() => validateFormula('sma(x, 7)', { symbols: ['x'], allowedWindows: [5, 10] }), /not in allowed/);
  assert.throws(() => validateFormula('sma(x, y)', { symbols: ['x', 'y'], allowedWindows: [5] }), /numeric literal/);
  assert.doesNotThrow(() => validateFormula('sma(x, 5)', { symbols: ['x'], allowedWindows: [5] }));
});
test('non-finite input rejected and NaN input accepted', () => {
  assert.throws(() => evaluateFormula('sma(x, 5)', { x: [1, Infinity, 2, 3, 4, 5] }), /non-finite/);
  const r = evaluateFormula('sma(x, 2)', { x: [1, null, 3] });
});
test('NaN input via null is NaN', () => {
  const r = evaluateFormula('sma(x, 2)', { x: [1, NaN, 3, 4] }).values;
  assert.ok(isnan(r[1])); // window [1, NaN]
  assert.ok(isnan(r[2])); // window [NaN, 3]
  close(r[3], 3.5);
});
test('confidence: all operators have metadata', () => {
  for (const [name, def] of OPS) {
    assert.ok(def.category, name);
    assert.ok(Number.isInteger(def.minArgs), name);
  }
});
test('conditional NaN condition -> NaN', () => {
  const r = evaluateFormula('ifelse(x > 0, 1, 0)', { x: [1, NaN, -1] }).values;
  close(r[0], 1); assert.ok(isnan(r[1])); close(r[2], 0);
});
test('ts_hp with constant series equals constant', () => {
  const x = new Array(20).fill(7);
  const r = evaluateFormula('ts_hp_trend(x, 10, 100)', { x }).values;
  close(r[19], 7, 1e-9);
  close(evaluateFormula('ts_hp_cycle(x, 10, 100)', { x }).values[19], 0, 1e-9);
});
test('panel vector-matrix broadcast for two-input ts op', () => {
  // matrix x [T][2], vector y [T] -> rolling_corr must work per entity
  const T = 10;
  const x = Array.from({length: T}, (_, i) => [i + 1, 2 * i + 1]);
  const y = Array.from({length: T}, (_, i) => i + 1);
  const r = evaluateFormula('rolling_corr(x, y, 5)', { x, y });
  assert.equal(r.values.length, T);
  assert.equal(r.values[0].length, 2);
  close(r.values[9][0], 1, 1e-9);
  close(r.values[9][1], 1, 1e-9);
});
test('panel scalar broadcast', () => {
  const x = [[1, 2], [3, 4], [5, 6]];
  const r = evaluateFormula('x * 2', { x }).values;
  assert.deepEqual(r, [[2, 4], [6, 8], [10, 12]]);
});
test('deterministic repeat evaluation', () => {
  const data = { close: Array.from({length: 100}, (_, i) => 100 + Math.sin(i)) };
  const a = evaluateFormula('rolling_beta(close, sma(close, 5), 20)', data).values;
  const b = evaluateFormula('rolling_beta(close, sma(close, 5), 20)', data).values;
  assert.deepEqual(a, b);
});

test('all-NaN input propagates NaN without crash', () => {
  const x = new Array(30).fill(NaN);
  for (const f of ['sma(x,5)', 'ts_zscore(x,10)', 'ts_skew(x,10)', 'rsi(x,5)', 'ema(x,5)', 'ts_hp_trend(x,10,100)', 'pca_score(10,x,x)']) {
    const out = evaluateFormula(f, { x, close: x }).values;
    assert.ok(out.every(v => Number.isNaN(v)), f);
  }
});
test('zero volume / flat OHLC technical edges', () => {
  const T = 30;
  const x = new Array(T).fill(10), v = new Array(T).fill(0);
  assert.ok(isnan(evaluateFormula('cmf(high,low,close,volume,5)', { high: x, low: x, close: x, volume: v }).values[10]));
  close(evaluateFormula('mfi(high,low,close,volume,5)', { high: x, low: x, close: x, volume: v }).values[10], 50);
  assert.ok(isnan(evaluateFormula('vwap_rolling(high,low,close,volume,5)', { high: x, low: x, close: x, volume: v }).values[10]));
  close(evaluateFormula('obv(close,volume)', { close: x, volume: v }).values[10], 0);
});
test('PCA on constant variables returns NaN', () => {
  const x = new Array(30).fill(2), y = new Array(30).fill(3);
  allNaN(evaluateFormula('pca_score(10,x,y)', { x, y }).values.slice(0, 10));
});
test('invalid argument errors (window, alpha, colors)', () => {
  assert.throws(() => evaluateFormula('ts_std(x,1)', { x: [1,2,3] }), /window|w must/);
  assert.throws(() => evaluateFormula('ts_holt(x,1.5,0.1)', { x: Array.from({length:20},(_,i)=>i) }), /holt/);
  assert.throws(() => evaluateFormula('clip(x, 3, 1)', { x: [1,2,3] }), /clip/);
  assert.throws(() => evaluateFormula('x + y', { x: [1,2], y: [1,2,3] }), /length/);
});
test('calendar operators require dates and respect missing leading history', () => {
  assert.throws(() => evaluateFormula('cal_lag(x,1)', { x: [1,2,3] }), /dates/);
  const dates = ['2023-01-31','2023-02-28','2023-03-31','2024-01-31','2024-02-29'];
  const x = [1,2,3,4,5];
  const r = evaluateFormula('cal_lag(x,12)', { x }, { dates }).values;
  assert.ok(isnan(r[0]) && isnan(r[1]) && isnan(r[2]));
  close(r[3], 1); close(r[4], 2);
});
test('domain transforms box_cox/yeo_johnson', () => {
  const r = evaluateFormula('box_cox(x,0)', { x: [-1, 0, 1, Math.E] }).values;
  assert.ok(isnan(r[0]) && isnan(r[1])); close(r[2], 0); close(r[3], 1);
  const y = evaluateFormula('yeo_johnson(x,1)', { x: [-2, 0, 2] }).values;
  close(y[0], -2); close(y[1], 0); close(y[2], 2);
});

test('null entries are treated as NaN (JSON bridge semantics)', () => {
  const x = [null, 1, 2, null, 3, 4, 5, 6, 7, 8];
  const a = evaluateFormula('ts_mean(x, 2)', { x }).values;
  assert.ok(isnan(a[0]) && isnan(a[1]));
  close(a[2], 1.5);
  assert.ok(isnan(a[3]) && isnan(a[4]));
  close(a[5], 3.5);
});
test('formula tree emits all ten generators and expands DSL syntax', () => {
  const result = generateFormulaTree('ifelse(x > 0, log(1 + cos(x)), exp(-x) * sin(x) / 2)',{rewriteStable:false});
  assert.deepEqual(new Set(result.functions), new Set(['+', '-', '*', '/', 'exp', 'ln', 'if', '<', 'sin', 'cos']));
  assert.deepEqual(result.symbols, ['x']);
  assert.equal(result.tree.op, 'if');
  assert.deepEqual(result.tree.args[0], {
    type: 'operator', op: '<', args: [{ type: 'constant', value: 0 }, { type: 'symbol', name: 'x' }],
  });
  assert.deepEqual(generateFormulaTree('x > 0 ? x : 0 - x').tree, generateFormulaTree('if(0 < x, x, 0 - x)').tree);
});
test('formula tree expands composites into separate node occurrences', () => {
  const { tree, nodes } = generateFormulaTree('abs(x)');
  const xOccurrences = [tree.args[0].args[0], tree.args[1].args[1], tree.args[2]];
  assert.equal(nodes, 8);
  assert.equal(new Set(xOccurrences).size, 3);
  assert.ok(xOccurrences.every(node => node.type === 'symbol' && node.name === 'x'));
  assert.throws(() => generateFormulaTree('abs('.repeat(9) + 'x' + ')'.repeat(9)), { code: 'E_TREE_LIMIT' });
});
test('formula tree rejects expressions outside its basis', () => {
  assert.throws(() => generateFormulaTree('unregistered_operator(x)'), { code: 'E_UNKNOWN_FUNCTION' });
  assert.equal(generateFormulaTree('x ^ 2').tree.op, 'pow');
  assert.throws(() => generateFormulaTree('log(x, 10)'), { code: 'E_ARITY' });
  assert.throws(() => generateFormulaTree('x + y', { symbols: ['x'] }), { code: 'E_UNKNOWN_SYMBOL' });
  assert.throws(() => generateFormulaTree('[x, y]'), { code: 'E_FORBIDDEN_NODE' });
  assert.throws(() => generateFormulaTree('sin(true)'), { code: 'E_BAD_CONSTANT' });
});

console.log(`edge cases: passed=${passed} failed=${failed}`);
process.exit(failed ? 1 : 0);
