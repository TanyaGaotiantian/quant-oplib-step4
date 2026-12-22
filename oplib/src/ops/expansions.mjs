// Declarative formulas. Reduce and state nodes describe dependencies rather than
// calling the corresponding rolling, regression, or recursive candidate kernel.
export const literal = value => ({ type: 'constant', value });
export const node = (type, op, ...args) => ({ type, op, args });
export const op = (name, ...args) => node('operator', name, ...args);
const add = (a, b) => op('+', a, b);
const sub = (a, b) => op('-', a, b);
const mul = (a, b) => op('*', a, b);
const div = (a, b) => op('/', a, b);
const lt = (a, b) => op('<', a, b);
const choose = (c, a, b) => op('if', c, a, b);
const zero = literal(0), one = literal(1), two = literal(2), half = literal(0.5);
const invalid = div(one, zero);
const neg = x => sub(zero, x);
const abs = x => choose(lt(x, zero), neg(x), x);
const max = (a, b) => choose(lt(a, b), b, a);
const eq = (a, b) => choose(add(lt(a, b), lt(b, a)), zero, one);
const truth = a => choose(a, one, zero);
const total = xs => xs.reduce(add, zero);
const sqrt = x => op('sqrt', x);
const pow = (x, y) => op('pow', x, y);
const hundred = literal(100);
const current = index => ({ type: 'sample', index, at: 'anchor' });
const sample = index => ({ type: 'sample', index, at: 'cursor' });
const variable = name => ({ type: 'binding', name });
const bind = (name, value, body) => ({ ...node('scope', 'let', value, body), name });
const reduce = (method, body) => node('reduce', method, body);
const sum = body => reduce('compensated_sum', body);
const ordinarySum = body => reduce('sum', body);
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
const change = (x, k = one) => sub(div(x, lag(x, k)), one);
const zeroAware = (denominator, expression, fallback = invalid) =>
  choose(eq(denominator, zero), fallback, expression);
const mean = (sampleValue, n) => div(sum(sampleValue), n);
const variance = (sampleValue, n, ddof) =>
  bind('mean', mean(sampleValue, n), div(sum(square(sub(sampleValue, variable('mean')))), sub(n, ddof)));
const statistic = (x, w, method) => window(w, [x], reduce(method, sample(0)));
const min = (a, b) => choose(lt(a, b), a, b);
const clamp = (v, lo, hi) => min(hi, max(lo, v));
const meanWindow = (x, w) => window(w, [x], mean(sample(0), variable('width')));
const quantile = (q, sampleValue) => bind('sorted', sorted(sampleValue),
  bind('position', mul(sub(length(variable('sorted')), one), q),
    bind('lower', op('floor', variable('position')),
      bind('left', take(variable('sorted'), variable('lower')),
        add(variable('left'), mul(sub(variable('position'), variable('lower')),
          sub(take(variable('sorted'), op('ceil', variable('position'))), variable('left'))))))));
const median = sampleValue => bind('sorted', sorted(sampleValue),
  bind('middle', div(sub(length(variable('sorted')), one), two),
    bind('lo', op('floor', variable('middle')), bind('hi', op('ceil', variable('middle')),
      choose(eq(variable('lo'), variable('hi')), take(variable('sorted'), variable('lo')),
        div(add(take(variable('sorted'), variable('lo')), take(variable('sorted'), variable('hi'))), two))))));
const centered = body =>
  bind('meanX', mean(sample(0), variable('width')),
    bind('meanY', mean(sample(1), variable('width')),
      body(sub(sample(0), variable('meanX')), sub(sample(1), variable('meanY')))));
const centeredPair = (x, y, w, body) => window(w, [x, y], centered(body));
const pearsonBody = (limit = true) => centered((dx, dy) => {
  const r = div(ordinarySum(mul(dx, dy)), sqrt(mul(ordinarySum(square(dx)), ordinarySum(square(dy)))));
  return limit ? op('clip', r, literal(-1), one) : r;
});
const pearson = (x, y, w, limit = true) => window(w, [x, y], pearsonBody(limit));
const signedLeadLag = output => (x,y,w,limit) => ({
  ...node('iteration', 'signed_lag_argmax', x, y, w, limit, pearsonBody(), abs(variable('correlation'))),
  output, tie: ['absolute_lag','signed_lag'], availability: 'requires_rows_through_t_plus_maxLag',
});
const sampleStd = (x, w, ddof = one) => window(w, [x], sqrt(variance(sample(0), variable('width'), ddof)));
const semideviation = (x, w, positive) => window(w, [x],
  sqrt(div(ordinarySum(square(choose(positive ? lt(zero, sample(0)) : lt(sample(0), zero), sample(0), zero))), variable('width'))));
const regression = (y, x, w, output, rankRequired = false) => centeredPair(x, y, w, (dx, dy) =>
  bind('XX', ordinarySum(square(dx)),
    bind('slope', zeroAware(variable('XX'), div(ordinarySum(mul(dx, dy)), variable('XX')), rankRequired ? invalid : zero),
      bind('intercept', sub(variable('meanY'), mul(variable('slope'), variable('meanX'))),
        output === 'slope' ? variable('slope') : output === 'intercept' ? variable('intercept')
          : sub(current(1), add(variable('intercept'), mul(variable('slope'), current(0))))))));
const panelResidual = (y, x) => {
  const width = variable('width');
  const mx = variable('meanX'), my = variable('meanY');
  const dx = sub(sample(1), mx), dy = sub(sample(0), my);
  const slope = div(ordinarySum(mul(dx, dy)), ordinarySum(square(dx)));
  const b = variable('slope'), a = sub(my, mul(b, mx));
  const residual = sub(sample(0), add(a, mul(b, sample(1))));
  const mapped = mapEntities(choose(lt(width, literal(3)), invalid, residual));
  return panelMap([y, x], bind('meanX', div(ordinarySum(sample(1)), width),
    bind('meanY', div(ordinarySum(sample(0)), width), bind('slope', slope, mapped))));
};
const panelResidualTwo = (y, a, b) => {
  const design = [one, sample(1), sample(2)];
  const gram = tuple(...design.map(v => tuple(...design.map(u => ordinarySum(mul(v, u))))));
  const targets = tuple(...design.map(v => ordinarySum(mul(v, sample(0)))));
  const coefficients = node('iteration', 'pivoted_gaussian', gram, targets, literal(1e-14));
  const co = i => take(variable('coefficients'), literal(i));
  const fitted = add(add(co(0), mul(co(1), sample(1))), mul(co(2), sample(2)));
  return panelMap([y, a, b], bind('coefficients', coefficients,
    mapEntities(choose(lt(variable('width'), literal(4)), invalid, sub(sample(0), fitted)))));
};
const linearTime = (x, w, result) => {
  const n = variable('width');
  const t = sub(node('index', 'window_position'), one);
  const last = sub(n, one), mt = div(last, two), my = variable('mean');
  const dt = sub(t, mt), dy = sub(sample(0), my);
  const slope = div(ordinarySum(mul(dt, dy)), ordinarySum(square(dt)));
  const b = variable('slope'), a = sub(my, mul(b, mt));
  const trend = add(a, mul(b, last));
  const sst = ordinarySum(square(dy));
  const sse = ordinarySum(square(sub(sample(0), add(a, mul(b, t)))));
  const outputs = {
    slope: b, trend, residual: sub(current(0), trend), pct: div(mul(b, last), my),
    r2: zeroAware(sst, clamp(sub(one, div(sse, sst)), zero, one), zero),
  };
  return window(w, [x], bind('mean', mean(sample(0), n), bind('slope', slope, outputs[result])));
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
  add(mul(variable('alpha'), current(0)), mul(sub(one, variable('alpha')), variable('state'))));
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
  const total = add(gain, loss);
  return zeroAware(total, mul(literal(100), div(gain, total)), literal(50));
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
  const pred = add(stateAt(1), q);
  const gain = div(pred, add(pred, r));
  return node('recurrence', 'vector_state', x, tuple(value, zero),
    tuple(add(level, mul(gain, sub(value, level))), mul(sub(one, gain), pred)));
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

export const expansionRules = new Map(Object.entries({
  ...comparisons,
  abs, sign: x => sub(lt(zero, x), lt(x, zero)),
  min: (a, b) => choose(lt(a, b), a, b), max: (a, b) => choose(lt(a, b), b, a),
  relu: x => choose(lt(x, zero), zero, x), threshold: (x, boundary) => lt(boundary, x),
  and: (a, b) => mul(truth(a), truth(b)), or: (a, b) => truth(add(truth(a), truth(b))),
  not: a => choose(a, zero, one),
  log: primitive('ln'), ifelse: primitive('if'), exp: primitive('exp'), lt: primitive('<'),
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
    return choose(mul(lt(zero, x), lt(zero, previous)), sub(pow(div(x, previous), div(periods, w)), one), invalid);
  },
  yoy_of_yoy: (x, k = literal(12)) => change(change(x, k), k),
  momentum: change, mom_accel: (x, w) => diff(change(x, w), w),
  oi_change: diff, oi_pct_change: change,
  cal_lag: calendar, cal_diff: (x, k) => sub(x, calendar(x, k)),
  cal_pct_change: (x, k) => sub(div(x, calendar(x, k)), one),
  cal_yoy: (x, k) => sub(div(x, calendar(x, k)), one),
  ts_sum: (x, w) => statistic(x, w, 'compensated_sum'),
  ts_mean: meanWindow, sma: meanWindow, boll_mid: meanWindow, ts_lowpass: meanWindow,
  ts_min: (x, w) => statistic(x, w, 'min'), ts_max: (x, w) => statistic(x, w, 'max'),
  ts_range: (x, w) => window(w, [x], sub(reduce('max', sample(0)), reduce('min', sample(0)))),
  ts_variance: (x, w, ddof = one) => window(w, [x], variance(sample(0), variable('width'), ddof)),
  ts_std: sampleStd,
  boll_std: (x, w) => window(w, [x], sqrt(variance(sample(0), variable('width'), one))),
  ts_zscore: (x, w) => window(w, [x],
    div(sub(current(0), mean(sample(0), variable('width'))), sqrt(variance(sample(0), variable('width'), one)))),
  ts_cv: (x, w) => window(w, [x],
    div(sqrt(variance(sample(0), variable('width'), one)), abs(mean(sample(0), variable('width'))))),
  ts_mad: (x, w) => window(w, [x], bind('median', median(sample(0)), median(abs(sub(sample(0), variable('median')))))),
  ts_robust_z: (x, w) => window(w, [x], bind('median', median(sample(0)),
    div(sub(current(0), variable('median')), mul(literal(1.4826), median(abs(sub(sample(0), variable('median')))))))),
  ts_mean_abs_dev: (x, w) => window(w, [x], bind('mean', mean(sample(0), variable('width')),
    div(ordinarySum(abs(sub(sample(0), variable('mean')))), variable('width')))),
  ts_demean: (x, w) => sub(x, meanWindow(x, w)),
  ts_deviation: (x, w) => sub(x, meanWindow(x, w)),
  ts_deviation_pct: (x, w) => sub(div(x, meanWindow(x, w)), one),
  ts_dist_high_pct: (x, w) => sub(div(x, statistic(x, w, 'max')), one),
  ts_dist_low_pct: (x, w) => sub(div(x, statistic(x, w, 'min')), one),
  ts_slope: (x, w) => linearTime(x, w, 'slope'),
  ts_trend: (x, w) => linearTime(x, w, 'trend'),
  ts_r2: (x, w) => linearTime(x, w, 'r2'),
  ts_cycle: (x, w) => linearTime(x, w, 'residual'),
  ts_residual: (x, w) => linearTime(x, w, 'residual'),
  ts_slope_pct: (x, w) => linearTime(x, w, 'pct'),
  ts_drawdown: (x, w) => sub(div(x, statistic(x, w, 'max')), one),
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
  wma: (x, w) => window(w, [x], div(sum(mul(node('index', 'window_position'), sample(0))),
    div(mul(variable('width'), add(variable('width'), one)), two))),
  ts_upside_std: (x, w) => semideviation(x, w, true),
  ts_downside_std: (x, w) => semideviation(x, w, false),
  ts_vol_of_vol: (x, w1, w2) => sampleStd(sampleStd(x, w1), w2),
  ts_sum_if: (x, cond, w) => window(w, [x, cond], ordinarySum(choose(sample(1), sample(0), zero))),
  ts_count_if: (cond, w) => window(w, [cond], ordinarySum(truth(sample(0)))),
  ts_mean_if: (x, cond, w) => window(w, [x, cond], div(ordinarySum(choose(sample(1), sample(0), zero)), ordinarySum(truth(sample(1))))),
  rolling_cov: (x, y, w, ddof = one) => centeredPair(x, y, w, (dx, dy) =>
    div(ordinarySum(mul(dx, dy)), sub(variable('width'), ddof))),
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
      bind('offset', mul(k, sqrt(variance(sample(0), variable('width'), one))),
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
  mean_multi: (...xs) => div(total(xs), literal(xs.length)), sum_multi: (...xs) => total(xs),
  weighted_sum: (...xs) => total(xs.filter((_, i) => i % 2 === 0).map((x, i) => mul(x, xs[2*i+1]))),
  cs_mean: x => panel(x, div(ordinarySum(sample(0)), variable('width'))),
  cs_sum: x => panel(x, ordinarySum(sample(0))),
  cs_min: x => panel(x, reduce('min', sample(0))),
  cs_max: x => panel(x, reduce('max', sample(0))),
  cs_range: x => panel(x, sub(reduce('max', sample(0)), reduce('min', sample(0)))),
  cs_breadth: x => panel(x, div(ordinarySum(lt(zero, sample(0))), variable('width'))),
  cs_std: (x, ddof = one) => panel(x, sqrt(variance(sample(0), variable('width'), ddof))),
  cs_dispersion: x => panel(x, div(sqrt(variance(sample(0), variable('width'), one)), abs(div(ordinarySum(sample(0)), variable('width'))))),
  cs_iqr: x => panel(x, sub(quantile(literal(0.75), sample(0)), quantile(literal(0.25), sample(0)))),
  cs_high_low_spread: (x,p) => panel(x, sub(quantile(sub(one,p), sample(0)), quantile(p, sample(0)))),
  winsorize_ts: (x,lo,hi,w) => window(w, [x], clamp(current(0), quantile(lo, sample(0)), quantile(hi, sample(0)))),
  cs_median: x => panel(x, median(sample(0))),
  cs_quantile: (x, q) => panel(x, quantile(q, sample(0))),
  cs_resid: panelResidual, cs_resid2: panelResidualTwo,
}));
expansionRules.set('ts_percentile', expansionRules.get('ts_rank'));

export const fundamentalOperations = new Set(
  ['+', '-', '*', '/', 'exp', 'ln', 'if', '<', 'sin', 'cos', 'pow', 'sqrt', 'cbrt',
   'expm1', 'log1p', 'log2', 'log10', 'floor', 'ceil', 'round', 'isnan', 'isfinite', 'clip', 'nan_to_num']
);
