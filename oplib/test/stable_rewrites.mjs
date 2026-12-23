import assert from 'node:assert/strict';
import { evaluateFormula, evaluateFormulaTree, generateFormulaTree, stableRewriteRules } from '../src/index.mjs';

const identities = new Set(stableRewriteRules.map(rule=>rule.id));
assert.equal(identities.size,stableRewriteRules.length);
for (const rule of stableRewriteRules) {
  for (const field of ['pattern','replacement','equivalence','domain','missing','range','time','tests']) assert.ok(rule[field],rule.id);
}
const values = (expr,data,options={}) => evaluateFormula(expr,data,options).values;
function check(id, expr, data, expected) {
  assert.ok(identities.has(id));
  const result=evaluateFormula(expr,data,{includeRewrites:true});
  assert.ok(result.rewrites.applied.includes(id),expr);
  assert.deepEqual(result.values,expected,expr);
  assert.deepEqual(evaluateFormulaTree(expr,data).values,expected,expr);
  return result;
}

// log1p
check('LOG1P_INCREMENT','ln(1+x)',{x:[1e-30,-1e-30,-1,-2,null]},[1e-30,-1e-30,NaN,NaN,NaN]);
assert.deepEqual(values('ln(1+x)',{x:[1e-30]},{rewriteStable:false}),[0]);
// expm1
check('EXPM1_INCREMENT','exp(x)-1',{x:[1e-30,-1e-30,-1000,710,null]},[1e-30,-1e-30,-1,NaN,NaN]);
// log-ratio
const base=1e16;
check('LOG_POSITIVE_RATIO','ln(x)-log(y)',{x:[base+2,2,0,null],y:[base,0,2,2]},[Math.log1p(2/base),NaN,NaN,NaN]);
// relative-change
const dx=Number.EPSILON;
check('RELATIVE_CHANGE','safe_div(x,y)-1',{x:[1,1,-1,-1e308,1,null],y:[1+dx,0,-(1+dx),1e308,4,1]},
  [-dx/(1+dx),NaN,-dx/(1+dx),-2,-0.75,NaN]);
assert.deepEqual(values('x/x',{x:[2,-2,0,null]}),[1,1,NaN,NaN]);
assert.deepEqual(values('sqrt(x^2)',{x:[-2,2,0,null]}),[2,2,0,NaN]);
// compensated-sum
check('SUM_NEUMAIER','(x+y)+z',{x:[1e16,1e308,1],y:[1,1e308,null],z:[-1e16,-1e308,1]},[1,1e308,NaN]);
// weighted-sum
check('DOT_NEUMAIER','x*u + y*v + z*w',{x:[1e16,1e308,null],y:[1,-1e308,1],z:[-1e16,1,1],
  u:1,v:[1,2,1],w:1},[1,-1e308,NaN]);
// norm
check('SCALED_EUCLIDEAN_NORM','sqrt(x^2+y^2)',{x:[-3e200,3e-200,null],y:[4e200,4e-200,2]},
  [Math.hypot(-3e200,4e200),Math.hypot(3e-200,4e-200),NaN]);
// variance
check('CENTERED_POPULATION_VARIANCE','ts_mean(x^2,2)-sma(x,2)^2',{x:[1e16,1e16+2,null,1,5]},[NaN,1,NaN,NaN,4]);
assert.notEqual(generateFormulaTree('ts_mean(x^2,2)-ts_mean(x,3)^2').tree.rewrite,'CENTERED_POPULATION_VARIANCE');
// qr and recurrence
assert.match(JSON.stringify(generateFormulaTree('cs_resid2(x,y,z)').tree),/QR_LEAST_SQUARES/);
assert.match(JSON.stringify(generateFormulaTree('ema(x,2)').tree),/STABLE_CONVEX_UPDATE/);
assert.deepEqual(evaluateFormulaTree('ema(x,2)',{x:[null,2,4,null,8,12]}).values,[NaN,NaN,3,NaN,NaN,10]);
const residuals=evaluateFormulaTree('cs_resid2(x,y,z)',{x:[[0,3,0,7,4]],y:[[0,1,0,1,0]],z:[[0,0,0,1,1]]});
assert.ok(residuals.values[0].every(x=>Math.abs(x)<8*Number.EPSILON));
assert.ok(evaluateFormulaTree('cs_resid2(x,y,y)',{x:[[0,3,0,7,4]],y:[[0,1,0,1,0]]}).values[0].every(Number.isNaN));

// A nested rewrite would turn zero into a positive condition and select future data.
const dates=Array.from({length:7},(_,i)=>'2024-02-0'+(i+1));
const late='2024-02-10';
const data={x:Array(7).fill(1e-30), y:[1,2,4,3,5,7,4], z:[4,1,2,4,3,5,7], late:99};
const timing={dates,available_at:{x:dates,y:dates,z:dates,late},decision_at:dates,purpose:'backtest',includeRewrites:true};
const conditional='if(ln(1+x),late,y)';
assert.deepEqual(values(conditional,data),Array(7).fill(99));
const blocked=evaluateFormula(conditional,data,timing);
assert.deepEqual(blocked.values,data.y);
assert.deepEqual(blocked.rewrites.skippedForTiming,['LOG1P_INCREMENT']);
assert.deepEqual(blocked.rows,evaluateFormula(conditional,data,{...timing,rewriteStable:false}).rows);
const timedRoot=evaluateFormula('ln(1+x)',data,timing);
assert.deepEqual(timedRoot.values,data.x);
assert.deepEqual(timedRoot.rewrites.applied,['LOG1P_INCREMENT']);
const fill='nan_to_num(sqrt(y^2+z^2),late)';
const extreme={...data,y:Array(7).fill(1e200)};
assert.ok(evaluateFormula(fill,extreme,timing).rows.every(row=>row.status==='LOOKAHEAD_ERROR'));
assert.ok(evaluateFormula('sqrt(y^2+z^2)',extreme,timing).rows.every(row=>row.status==='NON_FINITE'));
for (const expr of ['ln(1+lead_lag_best_lag(y,z,3,1))','ln(1+nan_to_num(lead_lag_best_lag(y,z,3,1),0))',
  'if(exp(x)-1,late,y)','if(x,ln(1+late),y)','ts_mean(y^2,3)-ts_mean(y,3)^2']) {
  const before=evaluateFormula(expr,data,{...timing,rewriteStable:false});
  const after=evaluateFormula(expr,data,timing);
  assert.deepEqual(after.rows.map(r=>[r.status,r.available_at]),before.rows.map(r=>[r.status,r.available_at]),expr);
  for (const r of after.rows.filter(r=>r.status!=='OK')) assert.equal(r.value,null,expr);
}
assert.throws(()=>evaluateFormulaTree('ln(1+x)',data,timing),{code:'E_USE_TIMED_EVAL'});
console.log('Stable rewriting and availability checks passed');
