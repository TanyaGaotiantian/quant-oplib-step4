// Declarative formulas. Reduce and state nodes describe dependencies rather than
// calling the corresponding rolling, regression, or recursive candidate kernel.
import { stableControl } from '../stable-rewrites.mjs';
export const literal = value => ({ type: 'constant', value });
export const node = (type, op, ...args) => ({ type, op, args });
export const op = (name, ...args) => node('operator', name, ...args);
const add = (a, b) => op('+', a, b);
const sub = (a, b) => op('-', a, b);
const mul = (a, b) => op('*', a, b);
const div = (a, b) => op('/', a, b);
const lt = (a, b) => op('<', a, b);
const choose = (c, a, b) => node('branch','if', c, a, b);
const zero = literal(0), one = literal(1), two = literal(2), half = literal(0.5);
const invalid = div(one, zero);
const neg = x => sub(zero, x);
const abs = x => choose(lt(x, zero), neg(x), x);
const max = (a, b) => choose(lt(a, b), b, a);
const eq = (a, b) => choose(add(lt(a, b), lt(b, a)), zero, one);
const truth = a => choose(a, one, zero);
const total = xs => op('compensated_terms', ...xs);
const sqrt = x => op('sqrt', x);
const pow = (x, y) => op('pow', x, y);
const hundred = literal(100);
const current = index => ({ type: 'sample', index, at: 'anchor' });
const sample = index => ({ type: 'sample', index, at: 'cursor' });
const variable = name => ({ type: 'binding', name });
const bind = (name, value, body) => ({ ...node('scope', 'let', value, body), name });
const reduce = (method, body) => node('reduce', method, body);
const sum = body => reduce('compensated_sum', body);
const ordinarySum = sum;
const square = x => mul(x, x);
const sorted = x => node('sort', 'ascending', x);
const take = (xs, index) => node('index', 'take', xs, index);
const length = xs => node('index', 'length', xs);
const window = (width, inputs, body) => node('window', 'trailing', width, body, ...inputs);
const panel = (input, body) => node('panel', 'finite_entities', input, body);
const panelMap = (inputs, body) => node('panel', 'map_complete_entities', body, ...inputs);
const tuple = (...items) => node('matrix', 'tuple', ...items);
const mapEntities = body => node('iteration', 'map_entities', body);
const lag = (x, k = one) => node('history', 'observation', x, k);
const calendar = (x, k) => node('history', 'calendar_month', x, k);
const diff = (x, k = one) => sub(x, lag(x, k));
const ratioChange = (x,y) => op('simple_return',x,y);
const change = (x,k=one) => ratioChange(x,lag(x,k));
const zeroAware = (denominator, expression, fallback = invalid) =>
  choose(eq(denominator, zero), fallback, expression);
const mean = sampleValue => reduce('scaled_mean', sampleValue);
const collect = sampleValue => reduce('collect', sampleValue);
const center = sampleValue => node('numeric','center_and_scale',collect(sampleValue));
const component = (data,key) => ({...node('index','component',data),key});
const cursor = node('index','window_position');
const offset = sub(cursor,one);
const centeredAt = (data,index=offset) => take(component(data,'values'),index);
const rescale = (value, exponent) => node('numeric','rescale_power_of_two',value,exponent);
const moment = (sampleValue,n,ddof,result) => {
  const data=variable('centeredSamples'), exponent=component(data,'exponent');
  const deviation=centeredAt(data), ratio=div(sum(square(deviation)),sub(n,ddof));
  const value=result==='variance' ? rescale(ratio,mul(two,exponent))
    : result==='standard_deviation' ? rescale(sqrt(ratio),exponent)
      : div(centeredAt(data,sub(n,one)),sqrt(ratio));
  return bind('centeredSamples',center(sampleValue),value);
};
const statistic = (x, w, method) => window(w, [x], reduce(method, sample(0)));
const min = (a, b) => choose(lt(a, b), a, b);
const clamp = (v, lo, hi) => min(hi, max(lo, v));
const meanWindow = (x, w) => window(w, [x], mean(sample(0), variable('width')));
const quantile = (q, sampleValue) => bind('sorted', sorted(sampleValue),
  bind('position', mul(sub(length(variable('sorted')), one), q),
    bind('lower', op('floor', variable('position')),
      bind('left', take(variable('sorted'), variable('lower')),
        op('blend', variable('left'), take(variable('sorted'), op('ceil', variable('position'))),
          sub(variable('position'), variable('lower')))))));
const median = sampleValue => bind('sorted', sorted(sampleValue),
  bind('middle', div(sub(length(variable('sorted')), one), two),
    bind('lo', op('floor', variable('middle')), bind('hi', op('ceil', variable('middle')),
      choose(eq(variable('lo'), variable('hi')), take(variable('sorted'), variable('lo')),
        op('blend', take(variable('sorted'), variable('lo')), take(variable('sorted'), variable('hi')), half))))));
const pairMoment = body => bind('pairX',center(sample(0)),bind('pairY',center(sample(1)),
  body(centeredAt(variable('pairX')),centeredAt(variable('pairY')),
    add(component(variable('pairX'),'exponent'),component(variable('pairY'),'exponent')))));
const pearsonBody = () => pairMoment((dx,dy) => {
  const numerator = sum(mul(dx,dy));
  const den = sqrt(mul(sum(square(dx)),sum(square(dy))));
  const r=op('clip',div(numerator,den),literal(-1),one);
  const sign=sub(lt(zero,numerator),lt(numerator,zero));
  return choose(eq(variable('width'),two),choose(lt(zero,den),sign,invalid),r);
});
const pearson = (x, y, w, limit = true) => window(w, [x, y], pearsonBody(limit));
const signedLeadLag = output => (x,y,w,limit) => ({
  ...node('iteration', 'signed_lag_argmax', x, y, w, limit, pearsonBody(), abs(variable('correlation'))),
  output, tie: ['absolute_lag','signed_lag'], availability: 'requires_rows_through_t_plus_maxLag',
});
const sampleStd = (x,w,ddof=one) => window(w,[x],moment(sample(0),variable('width'),ddof,'standard_deviation'));
const semideviation = (x, w, positive) => window(w, [x],
  node('numeric','quadratic_mean',collect(choose(positive ? lt(zero,sample(0)) : lt(sample(0),zero),sample(0),zero)),variable('width')));
const fit = (y,x)=>node('iteration','centered_ols',collect(y),collect(x));
const regression = (y, x, w, output, rankRequired = false) => window(w,[y,x],
  bind('fit',fit(sample(0),sample(1)),
    rankRequired ? zeroAware(component(variable('fit'),'sxx'),component(variable('fit'),output))
      : component(variable('fit'),output)));
const panelResidual = (y,...xs) => {
  const required = literal(xs.length+2);
  const design = tuple(...xs.map((_,i)=>collect(sample(i+1))));
  return panelMap([y,...xs],stableControl('QR_LEAST_SQUARES',collect(sample(0)),design,required));
};
const linearTime = (x, w, result) => {
  const n = variable('width');
  const t = sub(node('index', 'window_position'), one);
  const b = component(variable('fit'),'slope');
  const residual = component(variable('fit'),'residual');
  const outputs = {
    slope: b, trend: sub(current(0),residual), residual,
    pct: div(mul(b,sub(n,one)),mean(sample(0))), r2: component(variable('fit'),'r2'),
  };
  return window(w,[x],bind('fit',fit(sample(0),t),outputs[result]));
};
const hlcWindow = (h, l, c, w, body) => window(w, [h, l, c],
  bind('high', reduce('max', sample(0)), bind('low', reduce('min', sample(1)),
    bind('span', sub(variable('high'), variable('low')), body))));
const stoch = (h, l, c, w) => hlcWindow(h, l, c, w, zeroAware(variable('span'),
  div(mul(hundred, sub(current(2), variable('low'))), variable('span')), literal(50)));
const crossing = (a, b, firstIsZero = false) => {
  const crossed = mul(lt(b, a), choose(lt(lag(b), lag(a)), zero, one));
  if (!firstIsZero) return crossed;
  return choose(eq(node('index', 'row'), zero), mul(zero, lt(a, b)), crossed);
};
const smoother = (x, w, alpha) => node('recurrence', 'contiguous_sma_seed', x, w, alpha,
  mean(sample(0), variable('width')),
  stableControl('STABLE_CONVEX_UPDATE',variable('state'),current(0),variable('alpha')));
const ema = (x, w) => smoother(x, w, div(two, add(w, one)));
const wilder = (x, w) => smoother(x, w, div(one, w));
const trueRange = (h, l, c) => {
  const spread = sub(h, l);
  const previous = lag(c);
  return choose(eq(node('index', 'row'), zero), spread,
    max(spread, max(abs(sub(h, previous)), abs(sub(l, previous)))));
};
const atr = (h, l, c, w) => wilder(trueRange(h, l, c), w);
const rsi = (x, w, smooth) => {
  const change = diff(x);
  const gain = smooth(max(change, zero), w);
  const loss = smooth(max(neg(change), zero), w);
  return op('nonnegative_share_percent',gain,loss);
};
const streak = (x, w) => {
  const d = diff(x);
  const s = sub(lt(zero, d), lt(d, zero));
  return node('iteration', 'backward_count_while', s, w, eq(sample(0), current(0)), current(0));
};
const positiveRatio = (x, w, down = false) => window(w, [diff(x)],
  bind('up', ordinarySum(lt(zero, sample(0))),
    bind('down', ordinarySum(lt(sample(0), zero)),
      bind('nonzero', add(variable('up'), variable('down')),
        down ? sub(one, zeroAware(variable('nonzero'), div(variable('up'), variable('nonzero')), half))
          : zeroAware(variable('nonzero'), div(variable('up'), variable('nonzero')), half)))));
const stateAt = index => take(variable('state'), literal(index));
const kalman = (x, q, r) => {
  const value = current(0), level = stateAt(0);
  const scale=max(max(stateAt(1),q),r);
  const normalized=add(div(stateAt(1),scale),div(q,scale));
  const gain=div(normalized,add(normalized,div(r,scale)));
  return node('recurrence', 'vector_state', x, tuple(value, zero),
    tuple(stableControl('STABLE_CONVEX_UPDATE',level,value,gain),mul(gain,r)));
};
const holt = (x, alpha, beta) => {
  const value = current(0), level = stateAt(0), trend = stateAt(1), initialized = stateAt(2);
  const nextLevel = add(mul(alpha, value), mul(sub(one, alpha), add(level, trend)));
  const nextTrend = add(mul(beta, sub(nextLevel, level)), mul(sub(one, beta), trend));
  return node('recurrence', 'vector_state', x, tuple(value, zero, zero),
    tuple(choose(initialized, nextLevel, value), choose(initialized, nextTrend, sub(value, level)), one));
};
const minmax = (x, w) => window(w, [x],
  bind('lo', reduce('min', sample(0)), bind('hi', reduce('max', sample(0)),
    bind('spread', sub(variable('hi'), variable('lo')),
      zeroAware(variable('spread'), div(sub(current(0), variable('lo')), variable('spread')), half)))));
const comparisons = {
  gt: (a, b) => lt(b, a), ge: (a, b) => choose(lt(a, b), zero, one),
  le: (a, b) => choose(lt(b, a), zero, one), eq,
  ne: (a, b) => add(lt(a, b), lt(b, a)),
};
const primitive = name => (...args) => op(name, ...args);

const collection = (kind, ...args) => node('collection',kind,...args);
const item = variable('item'), itemIndex=variable('index');
const integerRange = (from,to) => collection('range',from,to);
const mapItems = (xs,body) => collection('map',xs,body);
const filterItems = (xs,body) => collection('filter',xs,body);
const sumItems = xs => collection('sum',xs);
const last = xs => collection('last',xs);
const ranks = xs => collection('average_ranks',xs);
const rankCorrelation = (a,b) => collection('pearson',ranks(a),ranks(b));
const constVector = xs => tuple(...xs.map(literal));
const matrixOp = (kind,...args) => node('matrix',kind,...args);
const finite = x => op('isfinite',x);
const positive = x => lt(zero,x);
const hundredthShare = (numerator,denominator,zeroValue=invalid) =>
  zeroAware(denominator,mul(hundred,div(numerator,denominator)),zeroValue);
const finiteScale = x => bind('absoluteScale',reduce('max',abs(x)),
  collect(zeroAware(variable('absoluteScale'),div(abs(x),variable('absoluteScale')),zero)));
const typicalPrice = (...xs) => op('scaled_mean_terms',...xs);
const clipAt = (x,lo,hi) => min(hi,max(lo,x));
const maxDrawdown = (x,w) => window(w,[x],bind('prefix',collection('with_prefix_max',collect(sample(0))),
  collection('min',mapItems(variable('prefix'),
    choose(positive(take(item,zero)),ratioChange(take(item,zero),take(item,one)),invalid)))));
const extremePosition = (sampleValue,high) => collection('arg_extreme_first',collect(sampleValue),literal(high ? 1 : -1));
const since = (x,w,high) => window(w,[x],sub(sub(variable('width'),one),extremePosition(sample(0),high)));
const aroon = (x,w,high) => window(w,[x],div(mul(hundred,extremePosition(sample(0),high)),sub(variable('width'),one)));
const adjacentSigns = (x,w) => {
  const direction = sub(lt(lag(x),x),lt(x,lag(x)));
  return window(w,[direction],bind('changes',filterItems(collect(sample(0)),lt(zero,abs(item))),
    bind('pairs',collection('neighbor_pairs',variable('changes')),
      div(sumItems(mapItems(variable('pairs'),eq(take(item,zero),take(item,one)))),length(variable('pairs'))))));
};
const conditionalPearson = (x,y,c,w) => {
  const selection=filterItems(integerRange(zero,variable('width')),positive(take(variable('mask'),item)));
  const extract=name=>mapItems(variable('selected'),take(variable(name),item));
  const statistic=bind('selected',selection,collection('pearson',extract('left'),extract('right')));
  return window(w,[x,y,c],bind('left',collect(sample(0)),
    bind('right',collect(sample(1)),bind('mask',collect(sample(2)),statistic))));
};
const hpTrend = (x,w,lambda) => window(w,[x],
  last(matrixOp('solve_banded_spd',matrixOp('penalized_stencil_gram',w,constVector([1,-2,1]),lambda),collect(sample(0)))));
const standardizedMoment = (x,w,order) => {
  const n = variable('width'), data = variable('normalized'), v = centeredAt(data);
  const variance = variable('m2'), moment = variable('mk');
  const skew = mul(div(sqrt(mul(n,sub(n,one))),sub(n,two)),div(moment,pow(variance,literal(1.5))));
  const g2 = sub(div(moment,square(variance)),literal(3));
  const excess = mul(div(sub(n,one),mul(sub(n,two),sub(n,literal(3)))),add(mul(add(n,one),g2),literal(6)));
  return window(w,[x],bind('normalized',center(sample(0)),bind('m2',mean(square(v)),
    bind('mk',mean(pow(v,literal(order))),order===3 ? skew : excess))));
};
const topContribution = (x,p) => bind('shares',finiteScale(x),
  bind('sortedShares',collection('sort_descending',variable('shares')),
    bind('count',max(one,op('floor',mul(length(variable('shares')),p))),
      div(sumItems(collection('slice',variable('sortedShares'),zero,variable('count'))),sumItems(variable('shares'))))));
const concentration = x => bind('shares',finiteScale(x),bind('mass',sumItems(variable('shares')),
  sumItems(mapItems(variable('shares'),square(div(item,variable('mass')))))));
const jumpFraction = (x,w,z) => window(w,[x],bind('normalized',center(sample(0)),
  bind('cutoff',mul(z,sqrt(div(sum(square(centeredAt(variable('normalized')))),sub(variable('width'),one)))),
    choose(finite(variable('cutoff')),mean(lt(variable('cutoff'),abs(centeredAt(variable('normalized'))))),zero))));
const frequencyBin = (x,w,k) => window(w,[x],bind('quantiles',sorted(sample(0)),
  sumItems(mapItems(integerRange(one,k),
    lt(collection('quantile_type7',variable('quantiles'),div(item,k)),current(0))))));
const demean = () => bind('average',mean(sample(0)),mapEntities(sub(sample(0),variable('average'))));
const zscores = () => collection('standardize',collect(sample(0)));
const partition = (x,g,body) => ({...node('panel','partition_entities',body,x,g),groupColumn:1});
const madClip = (value,multiplier,body) => bind('median',median(sample(0)),
  bind('span',mul(mul(multiplier,literal(1.4826)),median(abs(sub(sample(0),variable('median'))))),
    body(clipAt(value,sub(variable('median'),variable('span')),add(variable('median'),variable('span'))))));
const pca = (w,...xs) => {
  const columns = tuple(...xs.map((_,i)=>collect(sample(i))));
  const endpoints = tuple(...xs.map((_,i)=>last(collection('standardize',collect(sample(i))))));
  const eigen=matrixOp('largest_symmetric_eigenpair',matrixOp('correlation_gram',columns),w);
  const loading=variable('loading'), loadingSum=variable('loadingSum');
  const sign=choose(lt(loadingSum,zero),literal(-1),
    choose(eq(loadingSum,zero),choose(lt(take(loading,zero),zero),literal(-1),one),one));
  return window(w,xs,bind('eigen',eigen,bind('loading',component(variable('eigen'),'vector'),
    bind('loadingSum',sumItems(loading),mul(sign,matrixOp('dot',loading,endpoints))))));
};
const gainLoss = (x,w,method) => {
  const d = diff(x);
  return op(method,meanWindow(max(d,zero),w),meanWindow(max(neg(d),zero),w));
};
const cci = (h,l,c,w) => window(w,[typicalPrice(h,l,c)],bind('data',center(sample(0)),
  bind('mad',mean(abs(centeredAt(variable('data')))),
    zeroAware(variable('mad'),div(div(centeredAt(variable('data'),sub(variable('width'),one)),variable('mad')),literal(0.015)),zero))));
const compensatedPrefix = x => node('recurrence','compensated_prefix',x);
const clv = (h,l,c) => zeroAware(sub(h,l),div(sub(sub(c,l),sub(h,c)),sub(h,l)),mul(zero,c));
const obvTerms = (c,v) => {
  const prev=lag(c);
  const up=lt(prev,c),down=lt(c,prev);
  return choose(eq(node('index','row'),zero),add(v,mul(zero,c)),mul(v,sub(up,down)));
};
const mfi = (h,l,c,v,w) => {
  const tp=add(typicalPrice(h,l,c),mul(zero,v)), previous=lag(tp);
  return window(w,[tp,previous,v],bind('gain',sum(choose(lt(sample(1),sample(0)),mul(sample(0),sample(2)),zero)),
      bind('loss',sum(choose(lt(sample(0),sample(1)),mul(sample(0),sample(2)),zero)),
        hundredthShare(variable('gain'),add(variable('gain'),variable('loss')),literal(50)))));
};
const falseBreakout = (x,w,k,high) => {
  const compare=high ? lt : (a,b)=>lt(b,a);
  const level=lag(statistic(x,w,high ? 'max' : 'min'));
  const marked=choose(compare(level,x),level,invalid);
  return choose(lt(node('index','row'),w),invalid,
    {...window(k,[x,marked],choose(finite(current(0)),
      lt(zero,sum(choose(mul(lt(cursor,variable('width')),finite(sample(1))),
        compare(current(0),sample(1)),zero))),invalid)),partial:true,allowMissing:true});
};
const divergence = (price,indicator,w,bearish) => {
  const extreme=(x)=>statistic(x,w,bearish ? 'max' : 'min');
  const p=extreme(price), i=extreme(indicator);
  return bearish ? mul(lt(lag(p,w),p),lt(i,lag(i,w))) : mul(lt(p,lag(p,w)),lt(lag(i,w),i));
};
const di = (h,l,c,w,positiveDI) => {
  const up=diff(h), down=sub(lag(l),l);
  const first=positiveDI ? up : down, other=positiveDI ? down : up;
  const dm=choose(mul(positive(first),lt(other,first)),first,zero);
  return div(mul(hundred,wilder(dm,w)),atr(h,l,c,w));
};
const adx = (h,l,c,w) => {
  const plus=di(h,l,c,w,true), minus=di(h,l,c,w,false);
  return wilder(hundredthShare(abs(sub(plus,minus)),add(plus,minus),zero),w);
};
const annualize = (value,ann) => mul(value,sqrt(ann));
const logReturn = (x,y) => op('log_ratio',x,y);
const squeeze = (h,l,c,w,k=two) => {
  const v=atr(h,l,c,w), spread=sampleStd(c,w), mid=abs(meanWindow(c,w));
  const bw=x=>div(mul(mul(two,k),x),mid);
  return choose(eq(v,zero),invalid,lt(bw(spread),bw(v)));
};

export const expansionRules = new Map(Object.entries({
  sinh: primitive('hyperbolic_sine'), cosh: primitive('hyperbolic_cosine'),
  ts_max_drawdown: maxDrawdown,
  ts_time_since_high: (x,w) => since(x,w,true), ts_time_since_low: (x,w) => since(x,w,false),
  ts_direction_consistency: adjacentSigns,
  rolling_rank_corr: (a,b,w) => window(w,[a,b],rankCorrelation(collect(sample(0)),collect(sample(1)))),
  conditional_corr: conditionalPearson,
  ts_hp_trend: hpTrend, ts_hp_cycle: (x,w,lambda) => sub(x,hpTrend(x,w,lambda)),
  ts_seasonal_adjust: (x,period) => ratioChange(x,node('history','strided_mean',x,period)),
  ts_skew: (x,w) => standardizedMoment(x,w,3), ts_kurt: (x,w) => standardizedMoment(x,w,4),
  ts_tail_contrib: (x,w,q) => window(w,[x],topContribution(sample(0),q)),
  ts_jump_fraction: jumpFraction, ts_bin: frequencyBin,
  cs_rank: x => panelMap([x],ranks(collect(sample(0)))),
  cs_pct: x => panelMap([x],bind('ranks',ranks(collect(sample(0))),
    mapEntities(zeroAware(sub(variable('width'),one),div(sub(take(variable('ranks'),offset),one),sub(variable('width'),one)),half)))),
  cs_demean: x => panelMap([x],demean()), cs_zscore: x => panelMap([x],zscores()),
  cs_concentration: x => panel(x,concentration(sample(0))),
  cs_top_contribution: (x,p) => panel(x,topContribution(sample(0),p)),
  cs_tail_contribution: (x,p) => panel(x,topContribution(sample(0),p)),
  cs_group_demean: (x,g) => partition(x,g,demean()), cs_group_zscore: (x,g) => partition(x,g,zscores()),
  cs_industry_neutral: (x,g) => partition(x,g,demean()),
  cs_rank_corr: (a,b) => panelMap([a,b],bind('rankCorr',choose(lt(variable('width'),literal(3)),invalid,
    rankCorrelation(collect(sample(0)),collect(sample(1)))),mapEntities(variable('rankCorr')))),
  box_cox: (x,lambda) => op('power_increment',op('ln',x),lambda),
  yeo_johnson: (x,lambda) => choose(lt(x,zero),neg(op('power_increment',op('log1p',neg(x)),sub(two,lambda))),
    op('power_increment',op('log1p',x),lambda)),
  normal_score: primitive('normal_quantile'), probit: primitive('normal_quantile'), norm_cdf: primitive('normal_probability'),
  bin_equal_width: (x,lo,hi,k) => clipAt(op('floor',mul(div(sub(x,lo),sub(hi,lo)),k)),zero,sub(k,one)),
  winsorize_cs: (x,lo,hi) => panelMap([x],bind('low',quantile(lo,sample(0)),bind('high',quantile(hi,sample(0)),
    mapEntities(clipAt(sample(0),variable('low'),variable('high')))))),
  winsorize_mad_ts: (x,k,w) => window(w,[x],madClip(current(0),k,v=>v)),
  winsorize_mad_cs: (x,k) => panelMap([x],madClip(sample(0),k,mapEntities)),
  ts_normal_score: (x,w) => op('normal_quantile',window(w,[x],
    mean(add(lt(sample(0),current(0)),mul(half,eq(sample(0),current(0))))))),
  pca_score: pca,
  mean_z: (w,...xs) => op('scaled_mean_terms',...xs.map(x=>window(w,[x],moment(sample(0),variable('width'),one,'zscore')))),
  cmo: (x,w) => gainLoss(x,w,'signed_share'), cci,
  obv: (c,v) => compensatedPrefix(obvTerms(c,v)),
  ad_line: (h,l,c,v) => compensatedPrefix(mul(clv(h,l,c),v)),
  cmf: (h,l,c,v,w) => window(w,[clv(h,l,c),v],node('numeric','weighted_mean',collect(sample(0)),collect(sample(1)))),
  mfi,
  vwap_rolling: (h,l,c,v,w) => window(w,[typicalPrice(h,l,c),v],node('numeric','weighted_mean',collect(sample(0)),collect(sample(1)))),
  false_breakout_up: (x,w,k) => falseBreakout(x,w,k,true), false_breakout_down: (x,w,k) => falseBreakout(x,w,k,false),
  bearish_divergence: (p,i,w) => divergence(p,i,w,true), bullish_divergence: (p,i,w) => divergence(p,i,w,false),
  adx, plus_di: (h,l,c,w) => di(h,l,c,w,true), minus_di: (h,l,c,w) => di(h,l,c,w,false),
  aroon_up: (x,w) => aroon(x,w,true), aroon_down: (x,w) => aroon(x,w,false),
  hist_vol: (x,w,ann=literal(252)) => annualize(sampleStd(logReturn(x,lag(x)),w),ann),
  parkinson_vol: (h,l,w,ann=literal(252)) => annualize(sqrt(div(meanWindow(square(logReturn(h,l)),w),literal(4*Math.LN2))),ann),
  garman_klass_vol: (o,h,l,c,w,ann=literal(252)) => annualize(sqrt(max(zero,meanWindow(
    sub(mul(half,square(logReturn(h,l))),mul(literal(2*Math.LN2-1),square(logReturn(c,o)))),w))),ann),
  vol_squeeze: squeeze,
  ...comparisons,
  abs, sign: x => sub(lt(zero, x), lt(x, zero)),
  min: (a, b) => choose(lt(a, b), a, b), max: (a, b) => choose(lt(a, b), b, a),
  relu: x => choose(lt(x, zero), zero, x), threshold: (x, boundary) => lt(boundary, x),
  and: (a, b) => mul(truth(a), truth(b)), or: (a, b) => truth(add(truth(a), truth(b))),
  not: a => choose(a, zero, one),
  log: primitive('ln'), ifelse: choose, exp: primitive('exp'), lt: primitive('<'),
  div, safe_div: div,
  ...Object.fromEntries('sin cos floor ceil round isnan isfinite log1p log10 log2 sqrt cbrt pow'.split(' ').map(name => [name, primitive(name)])),
  signed_log: x => mul(sub(lt(zero, x), lt(x, zero)), op('log1p', abs(x))),
  sign_amplitude: (x, p) => choose(lt(zero, p), mul(sub(lt(zero, x), lt(x, zero)), pow(abs(x), p)), invalid),
  sigmoid: x => choose(lt(x, zero), div(op('exp', x), add(one, op('exp', x))), div(one, add(one, op('exp', neg(x))))),
  softplus: x => choose(lt(literal(30), x), x, choose(lt(x, literal(-30)), op('exp', x), op('log1p', op('exp', x)))),
  tanh: x => {
    const magnitude = abs(x), sign = sub(lt(zero, x), lt(x, zero));
    const outside = neg(mul(two, magnitude));
    return choose(lt(literal(20), magnitude), sign,
      div(mul(sign, neg(op('expm1', outside))), add(one, op('exp', outside))));
  },
  zscore_fixed: (x, mu, sigma) => div(sub(x, mu), sigma),
  clip: primitive('clip'), nan_to_num: primitive('nan_to_num'),
  delay: lag, diff, diff2: (x, k = one) => diff(diff(x, k), k),
  pct_change: change, roc: change, returns: x => change(x),
  total_return: change, yoy: (x, k = literal(12)) => change(x, k),
  cagr: (x, w, periods = literal(252)) => {
    const previous = lag(x, w);
    return choose(mul(lt(zero, x), lt(zero, previous)), op('expm1',mul(op('log_ratio',x,previous),div(periods,w))), invalid);
  },
  yoy_of_yoy: (x, k = literal(12)) => change(change(x, k), k),
  momentum: change, mom_accel: (x, w) => diff(change(x, w), w),
  oi_change: diff, oi_pct_change: change,
  cal_lag: calendar, cal_diff: (x, k) => sub(x, calendar(x, k)),
  cal_pct_change: (x, k) => ratioChange(x,calendar(x,k)),
  cal_yoy: (x, k) => ratioChange(x,calendar(x,k)),
  ts_sum: (x, w) => statistic(x, w, 'compensated_sum'),
  ts_mean: meanWindow, sma: meanWindow, boll_mid: meanWindow, ts_lowpass: meanWindow,
  ts_min: (x, w) => statistic(x, w, 'min'), ts_max: (x, w) => statistic(x, w, 'max'),
  ts_range: (x, w) => window(w, [x], sub(reduce('max', sample(0)), reduce('min', sample(0)))),
  ts_variance: (x, w, ddof = one) => window(w, [x], moment(sample(0),variable('width'),ddof,'variance')),
  ts_std: sampleStd,
  boll_std: (x, w) => sampleStd(x,w),
  ts_zscore: (x, w) => window(w,[x],moment(sample(0),variable('width'),one,'zscore')),
  ts_cv: (x, w) => window(w, [x],
    div(moment(sample(0),variable('width'),one,'standard_deviation'), abs(mean(sample(0), variable('width'))))),
  ts_mad: (x, w) => window(w, [x], bind('median', median(sample(0)), median(abs(sub(sample(0), variable('median')))))),
  ts_robust_z: (x, w) => window(w, [x], bind('median', median(sample(0)),
    div(sub(current(0), variable('median')), mul(literal(1.4826), median(abs(sub(sample(0), variable('median')))))))),
  ts_mean_abs_dev: (x, w) => window(w, [x], bind('mean', mean(sample(0), variable('width')),
    div(ordinarySum(abs(sub(sample(0), variable('mean')))), variable('width')))),
  ts_demean: (x, w) => sub(x, meanWindow(x, w)),
  ts_deviation: (x, w) => sub(x, meanWindow(x, w)),
  ts_deviation_pct: (x, w) => ratioChange(x,meanWindow(x,w)),
  ts_dist_high_pct: (x, w) => ratioChange(x,statistic(x,w,'max')),
  ts_dist_low_pct: (x, w) => ratioChange(x,statistic(x,w,'min')),
  ts_slope: (x, w) => linearTime(x, w, 'slope'),
  ts_trend: (x, w) => linearTime(x, w, 'trend'),
  ts_r2: (x, w) => linearTime(x, w, 'r2'),
  ts_cycle: (x, w) => linearTime(x, w, 'residual'),
  ts_residual: (x, w) => linearTime(x, w, 'residual'),
  ts_slope_pct: (x, w) => linearTime(x, w, 'pct'),
  ts_drawdown: (x, w) => ratioChange(x,statistic(x,w,'max')),
  ts_highpass: (x, w) => sub(x, meanWindow(x, w)),
  ts_minmax: minmax, ts_range_position: minmax,
  ts_quantile: (x, w, q) => window(w, [x], quantile(q, sample(0))),
  ts_median: (x, w) => window(w, [x], median(sample(0))),
  ts_rank: (x, w) => window(w, [x], div(ordinarySum(add(lt(sample(0), current(0)), mul(half, eq(sample(0), current(0))))), variable('width'))),
  ts_win_rate: (x, w) => window(w, [x], div(ordinarySum(lt(zero, sample(0))), variable('width'))),
  ts_up_ratio: (x, w) => positiveRatio(x, w),
  ts_down_ratio: (x, w) => positiveRatio(x, w, true),
  ts_streak: streak, ts_run_length: streak,
  ts_cvar: (x, w, alpha) => window(w, [x], bind('k', max(one, op('floor', mul(alpha, variable('width')))),
    div(node('iteration', 'prefix_sum', sorted(sample(0)), variable('k')), variable('k')))),
  ts_hist_var: (x, w, alpha) => window(w, [x], quantile(alpha, sample(0))),
  ts_var: (x, w, alpha) => window(w, [x], quantile(alpha, sample(0))),
  ma_diff: (x, fast, slow) => sub(meanWindow(x, fast), meanWindow(x, slow)),
  ma_ratio: (x, fast, slow) => div(meanWindow(x, fast), meanWindow(x, slow)),
  wma: (x, w) => window(w,[x],node('numeric','weighted_mean',collect(sample(0)),collect(cursor))),
  ts_upside_std: (x, w) => semideviation(x, w, true),
  ts_downside_std: (x, w) => semideviation(x, w, false),
  ts_vol_of_vol: (x, w1, w2) => sampleStd(sampleStd(x, w1), w2),
  ts_sum_if: (x, cond, w) => window(w, [x, cond], ordinarySum(choose(sample(1), sample(0), zero))),
  ts_count_if: (cond, w) => window(w, [cond], ordinarySum(truth(sample(0)))),
  ts_mean_if: (x, cond, w) => window(w, [x, cond], div(ordinarySum(choose(sample(1), sample(0), zero)), ordinarySum(truth(sample(1))))),
  rolling_cov: (x,y,w,ddof=one) => window(w,[x,y],pairMoment((dx,dy,exponent)=>
    rescale(div(sum(mul(dx,dy)),sub(variable('width'),ddof)),exponent))),
  rolling_beta: (y, x, w) => regression(y, x, w, 'slope'),
  rolling_alpha: (y, x, w) => regression(y, x, w, 'intercept'),
  rolling_resid: (y, x, w) => regression(y, x, w, 'residual'),
  rolling_corr: pearson, ts_autocorr: (x, w, k) => pearson(x, lag(x, k), sub(w, k)),
  lead_lag_best_lag: signedLeadLag('lag'), lead_lag_best_corr: signedLeadLag('correlation'),
  price_volume_corr: (x, y, w) => pearson(x, y, w, false),
  price_oi_corr: (x, y, w) => pearson(x, y, w, false),
  corr_change: (x, y, w) => diff(pearson(x, y, w), w),
  orthogonality_resid: (y, x, w) => regression(y, x, w, 'residual', true),
  ema, ewma: (x, alpha) => smoother(x, one, alpha),
  ema_halflife: (x, h) => smoother(x, one,
    choose(lt(h, div(op('ln', two), literal(40))), one, neg(op('expm1', div(neg(op('ln', two)), h))))),
  ts_kalman: kalman, ts_holt: holt,
  macd_line: (x, fast, slow) => sub(ema(x, fast), ema(x, slow)),
  macd_signal: (x, fast, slow, signal) => ema(sub(ema(x, fast), ema(x, slow)), signal),
  macd_hist: (x, fast, slow, signal) => {
    const line = sub(ema(x, fast), ema(x, slow));
    return sub(line, ema(line, signal));
  },
  true_range: trueRange, atr, atr_sma: (h, l, c, w) => meanWindow(trueRange(h, l, c), w),
  rsi: (x, w) => rsi(x, w, wilder), rsi_sma: (x, w) => rsi(x, w, meanWindow),
  keltner_mid: (_h, _l, c, w) => ema(c, w),
  keltner_upper: (h, l, c, w, aw, k = two) => add(ema(c, w), mul(k, atr(h, l, c, aw))),
  keltner_lower: (h, l, c, w, aw, k = two) => sub(ema(c, w), mul(k, atr(h, l, c, aw))),
  trix: (x, w) => mul(literal(100), change(ema(ema(ema(x, w), w), w))),
  boll_upper: (x, w, k = two) => add(meanWindow(x, w), mul(k, sampleStd(x, w))),
  boll_lower: (x, w, k = two) => sub(meanWindow(x, w), mul(k, sampleStd(x, w))),
  boll_bandwidth: (x, w, k = two) => div(mul(mul(two, k), sampleStd(x, w)), abs(meanWindow(x, w))),
  boll_percent_b: (x, w, k = two) => window(w, [x],
    bind('mid', mean(sample(0), variable('width')),
      bind('offset', mul(k, moment(sample(0),variable('width'),one,'standard_deviation')),
        bind('lo', sub(variable('mid'), variable('offset')),
          bind('band', sub(add(variable('mid'), variable('offset')), variable('lo')),
            zeroAware(variable('band'), div(sub(current(0), variable('lo')), variable('band')), half)))))),
  donchian_high: (h, w) => statistic(h, w, 'max'), donchian_low: (l, w) => statistic(l, w, 'min'),
  donchian_mid: (h, l, w) => div(add(statistic(h, w, 'max'), statistic(l, w, 'min')), two),
  donchian_position: (h, l, c, w) => hlcWindow(h, l, c, w, zeroAware(variable('span'),
    div(sub(current(2), variable('low')), variable('span')), half)),
  stoch_k: stoch, stoch_d: (h, l, c, w, smooth) => meanWindow(stoch(h, l, c, w), smooth),
  williams_r: (h, l, c, w) => hlcWindow(h, l, c, w, zeroAware(variable('span'),
    div(mul(literal(-100), sub(variable('high'), current(2))), variable('span')), literal(-50))),
  volume_oscillator: (v, f, s) => div(mul(hundred, sub(meanWindow(v, f), meanWindow(v, s))), meanWindow(v, s)),
  tsi: (x, slow, fast) => {
    const momentum = change(x), top = ema(ema(momentum, slow), fast), bottom = ema(ema(abs(momentum), slow), fast);
    return zeroAware(bottom, div(mul(hundred, top), bottom), zero);
  },
  ma_cross_up: (x, f, s) => crossing(meanWindow(x, f), meanWindow(x, s)),
  ma_cross_down: (x, f, s) => crossing(meanWindow(x, s), meanWindow(x, f)),
  ma_bull_stack: (x, w1, w2, w3) => mul(lt(meanWindow(x, w2), meanWindow(x, w1)), lt(meanWindow(x, w3), meanWindow(x, w2))),
  cross_above: (a, b) => node('shape', 'align_series_pair', a, b, crossing(a, b, true)),
  cross_below: (a, b) => node('shape', 'align_series_pair', a, b, crossing(b, a, true)),
  breakout_up: (x, w) => lt(lag(statistic(x, w, 'max')), x),
  breakout_down: (x, w) => lt(x, lag(statistic(x, w, 'min'))),
  mean_multi: (...xs) => op('scaled_mean_terms',...xs), sum_multi: (...xs) => total(xs),
  weighted_sum: (...xs) => op('sum_products',...xs),
  cs_mean: x => panel(x, mean(sample(0))),
  cs_sum: x => panel(x, ordinarySum(sample(0))),
  cs_min: x => panel(x, reduce('min', sample(0))),
  cs_max: x => panel(x, reduce('max', sample(0))),
  cs_range: x => panel(x, sub(reduce('max', sample(0)), reduce('min', sample(0)))),
  cs_breadth: x => panel(x, div(ordinarySum(lt(zero, sample(0))), variable('width'))),
  cs_std: (x, ddof = one) => panel(x, moment(sample(0),variable('width'),ddof,'standard_deviation')),
  cs_dispersion: x => panel(x, div(moment(sample(0),variable('width'),one,'standard_deviation'), abs(mean(sample(0))))),
  cs_iqr: x => panel(x, sub(quantile(literal(0.75), sample(0)), quantile(literal(0.25), sample(0)))),
  cs_high_low_spread: (x,p) => panel(x, sub(quantile(sub(one,p), sample(0)), quantile(p, sample(0)))),
  winsorize_ts: (x,lo,hi,w) => window(w, [x], clamp(current(0), quantile(lo, sample(0)), quantile(hi, sample(0)))),
  cs_median: x => panel(x, median(sample(0))),
  cs_quantile: (x, q) => panel(x, quantile(q, sample(0))),
  cs_resid: panelResidual, cs_resid2: panelResidual,
}));
expansionRules.set('ts_percentile', expansionRules.get('ts_rank'));

export const fundamentalOperations = new Set(
  ['+', '-', '*', '/', 'exp', 'ln', 'if', '<', 'sin', 'cos', 'pow', 'sqrt', 'cbrt',
   'expm1', 'log1p', 'log2', 'log10', 'floor', 'ceil', 'round', 'isnan', 'isfinite', 'clip', 'nan_to_num']
);
