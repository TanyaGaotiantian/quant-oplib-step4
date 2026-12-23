import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import {
  compileFormula, evaluateFormula, evaluateFormulaTree, generateFormulaTree,
  evaluateBatch, getCatalog,
} from '../src/index.mjs';

const x = [null, 1, 2, 3, null, 7, 9, 12];
const dates = ['2024-01-15','2024-01-30','2024-01-31','2024-02-08','2024-02-29','2024-03-15','2024-03-31','2024-04-30'];
const options = { dates };
const eps = 1e-12;
function same(a, b) {
  if (Array.isArray(a)) {
    assert.equal(a.length, b.length);
    return a.forEach((value, i) => same(value, b[i]));
  }
  if (Number.isNaN(a)) assert.ok(Number.isNaN(b));
  else assert.ok(Number.isFinite(b) && Math.abs(a-b) <= eps + 1e-10 * Math.abs(a), `${a} != ${b}`);
}

const aliases = 'if(x<2,sin(x)+cos(x),ln(x)+pow(x,2))';
const canonical = 'ifelse(x<2,sin(x)+cos(x),log(x)+x^2)';
assert.deepEqual(evaluateFormula(aliases,{x},options).values, evaluateFormula(canonical,{x},options).values);
assert.deepEqual(generateFormulaTree(aliases).tree, generateFormulaTree(canonical).tree);
const timed = { dates, available_at: { x: dates } };
const a = evaluateFormula(aliases,{x},timed);
const b = evaluateFormula(canonical,{x},timed);
assert.ok(a.rows.some(row=>row.status === 'OK'));
assert.deepEqual(a.values, b.values);

for (const expr of ['round(x,0.5)', 'round(x,-309)', 'round(x,309)', 'ema(x,0)', 'cal_lag(x,0)', 'rolling_cov(x,x,2,3)']) {
  assert.throws(() => compileFormula(expr,{symbols:['x']}));
  assert.throws(() => evaluateFormulaTree(expr,{x},options));
  assert.throws(()=>evaluateFormula(expr,{x},timed));
}
assert.throws(() => evaluateFormula('round(x,y)',{x,y:x}), { code:'E_BAD_ARG' });
assert.deepEqual(evaluateFormula('round(x,-1)',{x:[-15,15]}).values, [-20,20]);
assert.deepEqual(evaluateFormula('ts_slope(x,100000000)',{x:[1,2]}).values,[NaN,NaN]);
assert.deepEqual(evaluateFormula('lead_lag_best_corr(x,x,100000000,99999999)',{x:[1,2]}).values,[NaN,NaN]);

const extra = { x, y: [1, 3, 5, 2, 7, null, 6, 9] };
const panel = { x: x.map((z,i) => [z, i+10]), y: extra.y };
for (const expr of [
  'ts_zscore(ema(x,2),2)', 'rolling_cov(x,y,2,0)', 'orthogonality_resid(x,y,2)',
  'ema_halflife(x,0.25)', 'ts_quantile(x,2,0.25)', 'ts_streak(x,3)',
  'ts_cvar(x,3,0.3)', 'cal_lag(x,1)', 'weighted_sum(y,0.5,x,0.5)',
  'mean_multi(y,x,1)', 'cs_quantile(x,0.25)', 'cs_mean(x)', 'rsi(x,2)',
]) {
  for (const cols of [extra,panel]) {
    same(evaluateFormula(expr,cols,options).values,evaluateFormulaTree(expr,cols,options).values);
  }
}
same(evaluateFormulaTree('ema(x,2)',{x:2},options).values,[NaN,2,2,2,2,2,2,2]);
assert.deepEqual(evaluateFormula('cs_mean(x)', { x:[1,2,3] }).values,[1,2,3]);
const fullPanel = {
  x:[[3,2,7,5,8],[1,2,3,4,5]],
  y:[[1,4,2,5,3],[1,2,3,4,5]],
  z:[[3,1,6,5,2],[1,2,3,4,5]],
};
const matrixCase = 'cs_resid2(x,y,z)';
const expandedMatrix = evaluateFormulaTree(matrixCase,fullPanel);
assert.ok(JSON.stringify(expandedMatrix.tree).includes('pivoted_householder_qr'));
same(evaluateFormula(matrixCase,fullPanel).values,expandedMatrix.values);
assert.ok(expandedMatrix.values[1].every(Number.isNaN));
for (const [expr, cols, expected] of [
  ['ts_mean(x,2)',{x:[1e308,1e308]},1e308],
  ['ts_mean(x,3)',{x:Array(3).fill(Number.MAX_VALUE)},Number.MAX_VALUE],
  ['ts_variance(x,2)',{x:[1e16,1e16+2]},2],
  ['ts_std(x,2)',{x:[-1e200,1e200]},Math.SQRT2*1e200],
  ['rolling_cov(x,y,2)',{x:[-1e200,1e200],y:[-1e-200,1e-200]},2],
  ['rolling_corr(x,y,2)',{x:[-1e200,1e200],y:[1e200,-1e200]},-1],
  ['wma(x,3)',{x:[1e308,1e308,1e308]},1e308],
  ['ema(x,2)',{x:[1e308,1e308,1e308]},1e308],
  ['ts_r2(x,3)',{x:[-1e200,0,1e200]},1],
  ['ts_residual(x,3)',{x:[-1e200,0,1e200]},0],
  ['rolling_resid(x,y,3)',{x:[-(2**660),0,2**660],y:[-(2**-660),0,2**-660]},0],
]) {
  same(expected,evaluateFormula(expr,cols).values.at(-1));
  same(expected,evaluateFormulaTree(expr,cols).values.at(-1));
}
const scaledRegression={x:[[0,3,0,7,4]],y:[[0,1e-200,0,1e-200,0]],z:[[0,0,0,1e200,1e200]]};
for (const engine of [evaluateFormula,evaluateFormulaTree]) {
  same(engine(matrixCase,scaledRegression).values[0],[0,0,0,0,0]);
}
same(Math.log1p(0.01),evaluateFormula('yeo_johnson(x,5e-324)',{x:[0.01]}).values[0]);
same(Math.LN2,evaluateFormula('box_cox(x,1e-18)',{x:[2]}).values[0]);
same(1e308,evaluateFormula('vwap_rolling(x,x,x,v,3)',{x:[1e308,1e308,1e308],v:[1e200,1e200,1e200]}).values.at(-1));
same(evaluateFormulaTree('pca_score(5,x,y)',extra,options).values,evaluateFormula('pca_score(5,x,y)',extra,options).values);
assert.equal(generateFormulaTree('ema(pca_score(5,x,y),2)').complete,true);
const traced = evaluateFormulaTree('ts_zscore(x,2)',extra,{...options,trace:true});
assert.ok(traced.trace.some(n=>n.type==='window'));
assert.ok(traced.trace.some(n=>n.type==='reduce' && Number.isInteger(n.anchor)));
assert.throws(() => evaluateFormulaTree('ts_zscore(x,2)',extra,{...options,maxWork:5}), {code:'E_IR_LIMIT'});

const inspection = evaluateFormula('1/x',{x:[0,2]}, {
  dates:dates.slice(0,2), available_at:{x:dates.slice(0,2)},
});
assert.deepEqual(inspection.values,[null,0.5]);
assert.deepEqual(inspection.rows.map(r=>r.status),['NON_FINITE','OK']);
const timedPanel = {x:[0,1,3,2,4,3], y:[2,0,1,3,2,4]};
const days = dates.slice(0,6);
const lead = 'lead_lag_best_lag(x,y,3,1)';
same(evaluateFormulaTree(lead,timedPanel).values,evaluateFormula(lead,timedPanel).values);
assert.ok(JSON.stringify(generateFormulaTree(lead).tree).includes('requires_rows_through_t_plus_maxLag'));
assert.throws(() => evaluateFormula(lead,timedPanel,{purpose:'backtest'}),{code:'E_NEED_AVAILABILITY'});
const blocked = evaluateFormula(lead,timedPanel,{
  purpose:'backtest', dates:days, decision_at:days, available_at:{x:days,y:days},
});
assert.equal(blocked.rows[3].status,'LOOKAHEAD_ERROR');
assert.equal(blocked.values.length, days.length);
assert.equal(blocked.rows[3].value,null);
const autocorrelation = {x:[1,2,null,4,7]};
const autocorr = 'ts_autocorr(x,5,3)';
same(evaluateFormulaTree(autocorr,autocorrelation).values,evaluateFormula(autocorr,autocorrelation).values);
const autocorrDates = dates.slice(0,5);
assert.deepEqual(evaluateFormula(autocorr,autocorrelation,{dates:autocorrDates, available_at:{x:autocorrDates}}).values,[null,null,null,null,1]);

const history = readFileSync(new URL('./fixtures/fred-dgs10-2024.csv',import.meta.url),'utf8')
  .trim().split('\n').slice(1).map(line=>line.split(','));
const marketDates = history.map(r=>r[0]);
const market = { y:history.map(r=>r[1] || null) };
let trials = 0;
for (const w of [2,3,5,10,20]) {
  for (const f of ['delay','total_return','ts_up_ratio','ema','ts_zscore','ts_rank','ts_variance']) {
    const expr=`${f}(y,${w})`;
    const candidate=evaluateFormula(expr,market,{dates:marketDates}).values;
    assert.ok(candidate.some(Number.isFinite),expr);
    same(candidate,evaluateFormulaTree(expr,market,{dates:marketDates}).values);
    trials++;
  }
}
same(evaluateFormula('cal_lag(y,1)',market,{dates:marketDates}).values,
  evaluateFormulaTree('cal_lag(y,1)',market,{dates:marketDates}).values);
const marketTimed = evaluateBatch(
  ['ema(y,5)','cal_lag(y,1)','ts_rank(y,5)','ts_zscore(y,10)'], market,
  { dates:marketDates, available_at:{ y:marketDates } },
);
assert.ok(marketTimed.every(x=>x.ok && x.rows.some(row=>row.status === "OK")));

const large = {x:Array.from({length:100000},(_,i)=>100 + Math.sin(i/31) + (i % 7)*0.001)};
const begin = performance.now();
const raw = evaluateFormula('ema(ts_zscore(x,20),10)',large).values;
const fastMs = performance.now()-begin;
assert.ok(Number.isFinite(raw.at(-1)));
const subset = {x:large.x.slice(0,10000)};
const beginIR = performance.now();
const expanded = evaluateFormulaTree('ema(ts_zscore(x,20),10)',subset).values;
const irMs = performance.now()-beginIR;
same(raw.slice(0,10000),expanded);
const catalog = getCatalog();
assert.equal(catalog.length,235);
assert.equal(new Set(catalog.map(op=>op.name)).size,235);
assert.ok(catalog.every(op=>op.formula && op.parameterConstraints && op.lookbackRule && op.numericalRule && op.expansionRule.status==='complete'));
console.log(JSON.stringify({ architecture:'PASS', market_trials:trials+1, kernel_rows:raw.length, kernel_ms:fastMs,
  market_timed:marketTimed.length, expanded_rows:expanded.length, expanded_ms:irMs }));
