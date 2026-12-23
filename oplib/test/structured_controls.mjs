import assert from 'node:assert/strict';
import { evaluateFormula, evaluateFormulaTree, generateFormulaTree } from '../src/index.mjs';

function compare(actual, expected) {
  if (Array.isArray(expected)) {
    assert.equal(actual.length,expected.length);
    expected.forEach((x,i)=>compare(actual[i],x));
  } else if (Number.isNaN(expected)) assert.ok(Number.isNaN(actual));
  else assert.ok(Math.abs(actual-expected)<=1e-12+1e-10*Math.abs(expected),`${actual} != ${expected}`);
}
function check(expr,data,controls) {
  const normal=evaluateFormula(expr,data,{rewriteStable:false});
  const expanded=evaluateFormulaTree(expr,data,{rewriteStable:false});
  compare(expanded.values,normal.values);
  assert.ok(expanded.complete);
  for (const op of controls) assert.ok(expanded.functions.includes(op),`${expr} must expose ${op}`);
}
const x=[10,10,13,8,9,11,null,7,6,12,11,11,12,8];
const y=[4,2,4,3,9,8,7,6,5,4,3,2,1,9];
const z=[1,3,2,6,8,5,4,2,8,2,7,2,9,4];
const prices={x,y,z,h:x.map(v=>v==null ? null : v+2),l:x.map(v=>v==null ? null : v-1),v:y};
for (const [expr,ops] of [
  ['ts_hp_cycle(x,4,8)',['penalized_stencil_gram','solve_banded_spd']],
  ['ts_hp_trend(x,4,0)',['solve_banded_spd']],
  ['pca_score(4,x,y)',['standardize','correlation_gram','largest_symmetric_eigenpair','dot']],
  ['pca_score(4,x,y,z)',['largest_symmetric_eigenpair','dot']],
  ['rolling_rank_corr(x,y,4)',['average_ranks','pearson']],
  ['conditional_corr(x,y,y>4,4)',['filter','pearson']],
  ['ts_bin(x,4,4)',['ascending','range','quantile_type7']],
  ['ts_seasonal_adjust(x,3)',['strided_mean']],
  ['ts_direction_consistency(x,3)',['neighbor_pairs','filter']],
  ['ts_max_drawdown(x,4)',['with_prefix_max','min']],
  ['ts_time_since_high(x,4)',['arg_extreme_first']],
  ['false_breakout_up(x,3,4)',['trailing','compensated_sum']],
  ['false_breakout_down(x,3,4)',['trailing','compensated_sum']],
  ['adx(h,l,x,2)',['contiguous_sma_seed','observation']],
  ['plus_di(h,l,x,2)',['contiguous_sma_seed']],
  ['minus_di(h,l,x,2)',['contiguous_sma_seed']],
  ['obv(x,v)',['compensated_prefix','observation']],
  ['ad_line(h,l,x,v)',['compensated_prefix']],
  ['mfi(h,l,x,v,2)',['trailing','compensated_sum']],
  ['winsorize_mad_ts(x,2,3)',['ascending','take']],
  ['aroon_down(x,3)',['arg_extreme_first']],
  ['vol_squeeze(h,l,x,3,2)',['center_and_scale','contiguous_sma_seed']],
]) check(expr,prices,ops);

const rows={x:[[3,3,null,7,3],[1,4,6,3,1]], y:[[2,3,4,1,3],[1,2,null,9,1]],g:[[1,1,1,2,null],[2,1,1,1,2]]};
for (const [expr,ops] of [
  ['cs_rank(x)',['average_ranks']],
  ['cs_pct(x)',['average_ranks','map_entities']],
  ['cs_group_zscore(x,g)',['partition_entities','standardize']],
  ['cs_industry_neutral(x,g)',['partition_entities','scaled_mean']],
  ['cs_rank_corr(x,y)',['map_complete_entities','average_ranks','pearson']],
  ['cs_top_contribution(x,0.4)',['sort_descending']],
  ['winsorize_cs(x,0.1,0.9)',['map_complete_entities','ascending']],
  ['winsorize_mad_cs(x,2)',['ascending','map_entities']],
]) check(expr,rows,ops);
for (const expr of ['ts_hp_trend(x,4,-1)','aroon_up(x,1)','winsorize_cs(x,0.9,0.1)','cs_top_contribution(x)',
  'bin_equal_width(x,3,3,4)','ts_tail_contrib(x,3,1)']) {
  assert.throws(()=>evaluateFormula(expr,prices));
  assert.throws(()=>evaluateFormulaTree(expr,prices));
}
// IR execution has a deterministic work bound even for very large quantile counts.
assert.throws(()=>evaluateFormulaTree('ts_bin(x,4,100000000)',prices,{maxWork:10000}),{code:'E_IR_LIMIT'});
assert.equal(generateFormulaTree('normal_score(0.25)').tree.op,'normal_quantile');
console.log('Structured matrix, group, rank, iteration and recurrence checks passed');
