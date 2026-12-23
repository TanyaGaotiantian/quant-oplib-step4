import { logRatio, neumaierSum, sumProducts, varianceOf } from './stats.mjs';
import { applyN } from './ops/scale.mjs';
import { applyTS1 } from './ops/timeseries.mjs';

const unparen = node => node?.type === 'ParenthesisNode' ? unparen(node.content) : node;
function argsOf(raw, names, arity) {
  const node = unparen(raw);
  const name = node?.type === 'FunctionNode' ? node.fn.name : node?.type === 'OperatorNode' ? node.op : null;
  return names.includes(name) && (arity == null || node.args.length === arity) ? node.args : null;
}
const constant = (node,value) => unparen(node)?.type === 'ConstantNode' && unparen(node).value === value;
const same = (a,b) => unparen(a).equals(unparen(b));
const squared = node => {
  const power = argsOf(node,['^','pow'],2);
  if (power && constant(power[1],2)) return power[0];
  const product = argsOf(node,['*'],2);
  return product && same(product[0],product[1]) ? product[0] : null;
};
const flattenSum = node => {
  const pair = argsOf(node,['+'],2);
  return pair ? pair.flatMap(flattenSum) : [node];
};
const replacement = (type,op,args) => ({type,op,args});
const local = (type,op,arity) => Object.freeze(replacement(type,op,Object.freeze(Array.from({length:arity},(_,i)=>'$'+i))));
const describe = (id,pattern,target,equivalence,domain,missing,range,time,tests) =>
  Object.freeze({id,pattern,replacement:target,equivalence,domain,missing,range,time,tests:Object.freeze(tests)});
const scalarDeps = 'Same original operand observations. Neither branch selection nor availability is inferred from a changed intermediate.';
const finiteInputs = 'All retained operands must be finite. Any missing operand propagates.';
const noDivision = 'No division. Final overflow becomes missing, and IEEE subnormals and zero are retained.';
const test = 'oplib/test/stable_rewrites.mjs';

const log1p = describe('LOG1P_INCREMENT','ln(1+x) or ln(x+1)',local('operator','log1p',1),
  'Natural log and exact unit addition. No reassociation across another operation.',
  'Finite x > -1.',finiteInputs,noDivision,scalarDeps,[test+'#log1p']);
const expm1 = describe('EXPM1_INCREMENT','exp(x)-1',local('operator','expm1',1),
  'Natural exponential less exactly one.','Any finite x.',finiteInputs,
  'A truly overflowing positive exponential remains missing. Negative exponential underflow yields -1.',
  scalarDeps,[test+'#expm1']);
const logDifference = describe('LOG_POSITIVE_RATIO','ln(x)-ln(y)',local('operator','log_ratio',2),
  'Logarithm of a positive ratio. For a small relative change, compute log1p((x-y)/y).',
  'Both operands must be finite and strictly positive.',finiteInputs,
  'Zero and negative operands remain missing. Use the original log difference if a ratio increment is too large or not representable.',
  scalarDeps,[test+'#log-ratio']);
const returnChange = describe('RELATIVE_CHANGE','x/y-1, div(x,y)-1 or safe_div(x,y)-1',local('operator','guarded_relative_change',2),
  'Uses (x-y)/y for close operands of the same sign. Retains x/y-1 elsewhere, including an overflowing difference.',
  'Finite x and finite nonzero y, including negative y.',finiteInputs,
  'Zero divisor and final overflow become missing. Legitimate subnormal results are kept.',scalarDeps,[test+'#relative-change']);
const summation = describe('SUM_NEUMAIER','Additive tree with at least three finite terms',local('operator','compensated_terms',3),
  'Associative addition of the same real terms, in their original encounter order.',
  'Algebraic addition only, without folding or dropping multiplicity.',finiteInputs,
  'Scaled fallback can recover intermediate overflow. Final overflow becomes missing.',scalarDeps,[test+'#compensated-sum']);
const weighted = describe('DOT_NEUMAIER','Sum of at least two binary products',local('operator','sum_products',4),
  'Dot product of original product operands. Source pair order is retained.',
  'Finite numeric factors with the same broadcasting contract.',finiteInputs,
  'Scaling can recover intermediate overflow if the final sum is representable. Extreme products can still underflow.',
  scalarDeps,[test+'#weighted-sum']);
const norm = describe('SCALED_EUCLIDEAN_NORM','sqrt(x^2 + y^2 + ...), at least two squares',local('operator','euclidean_norm',2),
  'Scaled Euclidean norm of the square bases. Bases may have either sign.',
  'Finite real operands. Exact square exponents use the literal 2.',finiteInputs,
  'Avoid intermediate squaring overflow and underflow. A nonrepresentable final norm is missing.',
  scalarDeps,[test+'#norm']);
const variance = describe('CENTERED_POPULATION_VARIANCE','ts_mean(x^2,w)-ts_mean(x,w)^2',local('window','centered_population_variance',2),
  'Population variance of the same strict trailing window. The two symbol trees and literal window widths must match.',
  'Positive safe integer literal w and a valid numeric time series or panel.',finiteInputs+' Warmup remains missing.',
  'Use two centered passes and a scaled sum of squares. Divisor is w. A nonrepresentable final variance is missing.',
  'Both original means and the replacement consume exactly rows t-w+1 through t. Timed evaluation checks the original window.',
  [test+'#variance']);
const qr = describe('QR_LEAST_SQUARES','Projection residual of full-rank design X with intercept, y−X(XᵀX)⁻¹Xᵀy',
  local('iteration','pivoted_householder_qr',3),'The same least-squares projection for a full-column-rank design.',
  'Finite complete-case columns and the registered minimum row count.',
  'The surrounding panel filter preserves exactly the same complete-case mask.',
  'Columns are centered and scaled. Rank-deficient solves return missing, based on a dimension-scaled tolerance.',
  'Only the original cross-section is used. No observations are added by pivoting.',[test+'#qr']);
const recurrence = describe('STABLE_CONVEX_UPDATE','(1-alpha)*state + alpha*sample',local('operator','blend',3),
  'Convex update with the same weight endpoints and finite seed.',
  'Finite predecessor and sample with 0 <= alpha <= 1.',
  'The enclosing recurrence controls warmup, missing values, seed and reset.',
  'Use difference form for same-sign values, convex products for opposite signs, and exact endpoint identities.',
  'The rewrite consumes the same initialized state and contemporaneous sample.',[test+'#recurrence']);

export const stableRewriteRules = Object.freeze([log1p,expm1,logDifference,returnChange,summation,weighted,norm,variance,qr,recurrence]);
const controlRules = new Map([qr,recurrence].map(rule=>[rule.id,rule]));
export function stableControl(id,...args) {
  const target=controlRules.get(id).replacement;
  return {...replacement(target.type,target.op,args),rewrite:id};
}

export function matchStableRewrite(node) {
  // Parentheses already have their own AST slot. Only replace real operation nodes.
  if (node.type === 'ParenthesisNode') return null;
  let operands;
  const unaryLog = argsOf(node,['ln','log'],1);
  if (unaryLog && (operands=argsOf(unaryLog[0],['+'],2))) {
    if (constant(operands[0],1)) return {rule:log1p,args:[operands[1]]};
    if (constant(operands[1],1)) return {rule:log1p,args:[operands[0]]};
  }
  const unaryRoot=argsOf(node,['sqrt'],1);
  if (unaryRoot) {
    const terms=flattenSum(unaryRoot[0]);
    const bases=terms.map(squared);
    if (bases.length>1 && bases.every(Boolean)) return {rule:norm,args:bases};
  }
  const difference=argsOf(node,['-'],2);
  if (difference) {
    const [left,right]=difference;
    const leftLog=argsOf(left,['log','ln'],1), rightLog=argsOf(right,['log','ln'],1);
    if (leftLog && rightLog) return {rule:logDifference,args:[leftLog[0],rightLog[0]]};
    if (constant(right,1)) {
      operands=argsOf(left,['exp'],1);
      if (operands) return {rule:expm1,args:operands};
      operands=argsOf(left,['/','div','safe_div'],2);
      if (operands) return {rule:returnChange,args:operands};
    }
    const leftMean=argsOf(left,['ts_mean','sma'],2);
    const rightBase=squared(right);
    const rightMean=rightBase && argsOf(rightBase,['ts_mean','sma'],2);
    if (leftMean && rightMean) {
      const x=squared(leftMean[0]), w=unparen(leftMean[1]);
      if (x && same(x,rightMean[0]) && same(leftMean[1],rightMean[1])
        && w.type==='ConstantNode' && Number.isSafeInteger(w.value) && w.value>0) {
        return {rule:variance,args:[x,leftMean[1]]};
      }
    }
  }
  if (argsOf(node,['+'],2)) {
    const terms=flattenSum(node);
    const products=terms.map(term=>argsOf(term,['*'],2));
    if (products.every(Boolean)) return {rule:weighted,args:products.flat()};
    if (terms.length>=3) return {rule:summation,args:terms};
  }
  return null;
}

// Only expose applied values, never original operands or rejected branch data.
export function stableReplacementValue(name, args, ctx) {
  if (name==='centered_population_variance') {
    const [x,w]=args;
    return applyTS1(x,ctx,col=>col.map((_,t)=>t>=w-1 ? varianceOf(col,t-w+1,t,0) : NaN));
  }
  const reducers = {
    log1p: ([x])=>Number.isFinite(x) && x>-1 ? Math.log1p(x) : NaN,
    expm1: ([x])=>Number.isFinite(x) ? Math.expm1(x) : NaN,
    log_ratio: ([x,y])=>logRatio(x,y),
    guarded_relative_change: ([x,y])=>{
      if (!Number.isFinite(x) || !Number.isFinite(y) || y===0) return NaN;
      const delta=x-y;
      return Math.abs(delta)<=Math.abs(y)/2 ? delta/y : x/y-1;
    },
    compensated_terms: neumaierSum,
    sum_products: vals=>sumProducts(vals.filter((_,i)=>i%2===0),vals.filter((_,i)=>i%2===1)),
    euclidean_norm: vals=>vals.every(Number.isFinite) ? Math.hypot(...vals) : NaN,
  };
  return applyN(args,reducers[name]);
}

export function planStableRewrites(ast) {
  const matches=new Map();
  ast.traverse((node,_path,parent)=>{
    if (argsOf(node,['+'],2) && argsOf(parent,['+'],2)) return;
    const match=matchStableRewrite(node);
    if (match) matches.set(node,match);
  });
  return matches;
}

export function preserveTimedMask(baseline, replacementValue) {
  if (Array.isArray(baseline)) return baseline.map((x,i)=>preserveTimedMask(x,replacementValue[i]));
  return Number.isFinite(baseline) && Number.isFinite(replacementValue) ? replacementValue : baseline;
}
