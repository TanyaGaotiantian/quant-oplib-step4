import { OplibError } from '../errors.mjs';
import { elementwiseOps } from './core.mjs';
import { timeseriesOps } from './timeseries.mjs';
import { crossSectionOps, distributionOps } from './crosssection.mjs';
import { technicalOps } from './technical.mjs';
import { scaleOps, combineOps } from './scale.mjs';
import { operatorContract, validateParameters } from './contracts.mjs';
import { mapUnary, numOut } from '../util.mjs';
import { expansionRules } from './expansions.mjs';

const OPS = new Map();
const FUNCTION_ALIASES = new Map([['ln', 'log'], ['if', 'ifelse']]);
export const INFIX_OPERATORS = Object.freeze({
  '+': 'add', '-': 'sub', '*': 'mul', '/': 'safe_div', '^': 'pow',
  '>': 'gt', '<': 'lt', '>=': 'ge', '<=': 'le', '==': 'eq', '!=': 'ne',
  and: 'and', or: 'or', not: 'not',
});

function reg(name, category, fn, meta = {}) {
  if (OPS.has(name)) throw new Error('duplicate operator ' + name);
  OPS.set(name, {
    name, category, fn,
    minArgs: meta.minArgs ?? null,
    maxArgs: meta.maxArgs ?? null,
    variadic: !!meta.variadic,
    windowArgs: meta.windowArgs ?? [],
    lagArgs: meta.lagArgs ?? [],
    paramArgs: meta.paramArgs ?? [],
    semantics: meta.semantics ?? '',
    formula: meta.formula ?? '',
    edge: meta.edge ?? '',
    requires: meta.requires ?? [],
    returns: meta.returns ?? 'series',
  });
}
function regAll(obj, category, metaMap = {}) {
  for (const [name, def] of Object.entries(obj)) {
    // raw functions vary; we won't auto-register those requiring ctx positioning
    const m = metaMap[name] || {};
    reg(name, category, def.fn, m);
  }
}

// ---------- core elementwise ----------
const coreMeta = {
  abs: { minArgs: 1, maxArgs: 1, formula: '|x|', semantics: 'elementwise absolute value' },
  sign: { minArgs: 1, maxArgs: 1, formula: 'sign(x) ∈ {-1,0,1}', semantics: 'sign, sign(0)=0' },
  floor: { minArgs: 1, maxArgs: 1 }, ceil: { minArgs: 1, maxArgs: 1 },
  round: { minArgs: 1, maxArgs: 2, paramArgs: [1], formula: 'round(x,n)', semantics: 'round half away from zero on x*10^n then /10^n' },
  exp: { minArgs: 1, maxArgs: 1 }, log: { minArgs: 1, maxArgs: 1, formula: 'ln(x), domain x>0', edge: 'x<=0 -> NaN (no complex numbers)' },
  log10: { minArgs: 1, maxArgs: 1, edge: 'x<=0 -> NaN' }, log2: { minArgs: 1, maxArgs: 1, edge: 'x<=0 -> NaN' },
  log1p: { minArgs: 1, maxArgs: 1, formula: 'ln(1+x)', edge: 'x<=-1 -> NaN' },
  sqrt: { minArgs: 1, maxArgs: 1, edge: 'x<0 -> NaN' }, cbrt: { minArgs: 1, maxArgs: 1 },
  tanh: { minArgs: 1, maxArgs: 1 }, sinh: { minArgs: 1, maxArgs: 1 }, cosh: { minArgs: 1, maxArgs: 1 },
  sigmoid: { minArgs: 1, maxArgs: 1, formula: '1/(1+e^-x) stable' }, relu: { minArgs: 1, maxArgs: 1, formula: 'max(x,0)' },
  softplus: { minArgs: 1, maxArgs: 1, formula: 'ln(1+e^x) stable' },
  clip: { minArgs: 3, maxArgs: 3, paramArgs: [1, 2], formula: 'min(hi, max(lo, x))', edge: 'lo>hi -> validation error; NaN propagates' },
  pow: { minArgs: 2, maxArgs: 2, edge: 'negative base with non-integer exponent -> NaN; 0^0=1; 0^negative -> NaN' },
  min: { minArgs: 2, maxArgs: 2, formula: 'min(a,b) elementwise' }, max: { minArgs: 2, maxArgs: 2, formula: 'max(a,b) elementwise' },
  div: { minArgs: 2, maxArgs: 2, formula: 'a/b, denominator 0 -> NaN' }, safe_div: { minArgs: 2, maxArgs: 2 },
  gt: { minArgs: 2, maxArgs: 2, returns: '0/1 series' }, ge: { minArgs: 2, maxArgs: 2, returns: '0/1 series' },
  lt: { minArgs: 2, maxArgs: 2, returns: '0/1 series' }, le: { minArgs: 2, maxArgs: 2, returns: '0/1 series' },
  eq: { minArgs: 2, maxArgs: 2, returns: '0/1 series' }, ne: { minArgs: 2, maxArgs: 2, returns: '0/1 series' },
  ifelse: { minArgs: 3, maxArgs: 3, formula: 'cond!=0 ? a : b', edge: 'cond NaN -> NaN' },
  and: { minArgs: 2, maxArgs: 2, returns: '0/1 series' }, or: { minArgs: 2, maxArgs: 2, returns: '0/1 series' }, not: { minArgs: 1, maxArgs: 1, returns: '0/1 series' },
  isnan: { minArgs: 1, maxArgs: 1, returns: '0/1 series' }, isfinite: { minArgs: 1, maxArgs: 1, returns: '0/1 series' },
  nan_to_num: { minArgs: 1, maxArgs: 2, paramArgs: [1], formula: 'NaN/Inf -> v (default 0)' },
  threshold: { minArgs: 2, maxArgs: 2, formula: 'x > th ? 1 : 0', returns: '0/1 series' },
  sign_amplitude: { minArgs: 2, maxArgs: 2, paramArgs: [1], formula: 'sign(x)*|x|^p, p>0' },
};
for (const [name, def] of Object.entries(elementwiseOps)) {
  reg(name, 'base', (args) => def.fn(...args), coreMeta[name] || {});
}

// ---------- time series ----------
function regTS(name, wargs, meta, callFn) {
  reg(name, 'time_series', callFn, { windowArgs: wargs, ...meta });
}
regTS('delay', [1], { minArgs: 1, maxArgs: 2, lagArgs: [1], formula: 'y_t = x_{t-n}, n observation rows', edge: 't<n -> NaN' }, (a, c) => timeseriesOps.delay.fn(a[0], a.length > 1 ? a[1] : 1, c));
for (const name of ['diff', 'pct_change', 'roc', 'diff2', 'yoy', 'yoy_of_yoy']) {
  regTS(name, [1], { minArgs: 1, maxArgs: 2, lagArgs: [1], formula: name === 'diff' ? 'x_t - x_{t-lag}' : name === 'diff2' ? 'diff(diff(x,lag),lag)' : name === 'pct_change' || name === 'roc' ? 'x_t/x_{t-lag}-1' : name === 'yoy' ? 'x_t/x_{t-lag}-1 (lag通常=12/252)' : 'pct_change(pct_change(x,lag),lag)' }, (a, c) => {
    const def = name === 'yoy' || name === 'yoy_of_yoy' ? 12 : 1;
    return timeseriesOps[name].fn(a[0], a.length > 1 ? a[1] : def, c);
  });
}
regTS('cagr', [1], { minArgs: 2, maxArgs: 3, paramArgs: [2], formula: '(x_t/x_{t-w})^(ppy/w)-1', edge: 'endpoints <=0 -> NaN' }, (a, c) => timeseriesOps.cagr.fn(a[0], a[1], c, a.length > 2 ? a[2] : 252));
regTS('total_return', [1], { minArgs: 2, maxArgs: 2, formula: 'x_t/x_{t-w}-1' }, (a, c) => timeseriesOps.total_return.fn(a[0], a[1], c));
for (const name of ['sma', 'ts_mean', 'ts_sum', 'ts_median', 'ts_min', 'ts_max', 'ts_range', 'ts_mad', 'ts_mean_abs_dev', 'ts_quantile', 'ts_rank', 'ts_percentile', 'ts_zscore', 'ts_robust_z', 'ts_deviation', 'ts_deviation_pct', 'ts_drawdown', 'ts_max_drawdown', 'ts_range_position', 'ts_dist_high_pct', 'ts_dist_low_pct', 'ts_time_since_high', 'ts_time_since_low', 'ts_slope', 'ts_r2', 'ts_slope_pct', 'ts_trend', 'ts_cycle', 'ts_residual', 'ema', 'ema_halflife', 'wma', 'ma_diff', 'ma_ratio', 'ts_highpass', 'ts_lowpass', 'ts_streak', 'ts_run_length', 'ts_direction_consistency', 'ts_up_ratio', 'ts_down_ratio', 'ts_win_rate', 'ts_autocorr', 'rolling_corr', 'rolling_cov', 'rolling_beta', 'rolling_alpha', 'rolling_resid', 'rolling_rank_corr', 'corr_change', 'conditional_corr', 'lead_lag_best_lag', 'lead_lag_best_corr', 'cal_lag', 'cal_diff', 'cal_pct_change', 'cal_yoy', 'ts_hp_trend', 'ts_hp_cycle', 'ts_seasonal_adjust', 'ts_kalman', 'ts_holt', 'ts_skew', 'ts_kurt', 'ts_cvar', 'ts_hist_var', 'ts_tail_contrib', 'ts_jump_fraction', 'ts_upside_std', 'ts_downside_std', 'ts_cv', 'ts_vol_of_vol', 'ts_mean_if', 'ts_sum_if', 'ts_count_if', 'ts_bin']) {
  const def = timeseriesOps[name];
  const meta = { minArgs: 1, maxArgs: 8 };
  // narrow arities
  const arity = {
    sma: [2,2], ts_mean: [2,2], ts_sum: [2,2], ts_median: [2,2], ts_min: [2,2], ts_max: [2,2], ts_range: [2,2],
    ts_mad: [2,2], ts_mean_abs_dev: [2,2], ts_quantile: [3,3], ts_rank: [2,2], ts_percentile: [2,2], ts_zscore: [2,2], ts_robust_z: [2,2],
    ts_deviation: [2,2], ts_deviation_pct: [2,2], ts_drawdown: [2,2], ts_max_drawdown: [2,2], ts_range_position: [2,2],
    ts_dist_high_pct: [2,2], ts_dist_low_pct: [2,2], ts_time_since_high: [2,2], ts_time_since_low: [2,2],
    ts_slope: [2,2], ts_r2: [2,2], ts_slope_pct: [2,2], ts_trend: [2,2], ts_cycle: [2,2], ts_residual: [2,2],
    ema: [2,2], ema_halflife: [2,2], wma: [2,2], ma_diff: [3,3], ma_ratio: [3,3], ts_highpass: [2,2], ts_lowpass: [2,2],
    ts_streak: [2,2], ts_run_length: [2,2], ts_direction_consistency: [2,2], ts_up_ratio: [2,2], ts_down_ratio: [2,2], ts_win_rate: [2,2],
    ts_autocorr: [3,3], rolling_corr: [3,3], rolling_cov: [3,4], rolling_beta: [3,3], rolling_alpha: [3,3], rolling_resid: [3,3],
    rolling_rank_corr: [3,3], corr_change: [3,3], conditional_corr: [4,4], lead_lag_best_lag: [4,4], lead_lag_best_corr: [4,4],
    cal_lag: [2,2], cal_diff: [2,2], cal_pct_change: [2,2], cal_yoy: [2,2], ts_hp_trend: [3,3], ts_hp_cycle: [3,3],
    ts_seasonal_adjust: [2,2], ts_kalman: [3,3], ts_holt: [3,3], ts_skew: [2,2], ts_kurt: [2,2], ts_cvar: [3,3], ts_hist_var: [3,3],
    ts_tail_contrib: [3,3], ts_jump_fraction: [3,3], ts_upside_std: [2,2], ts_downside_std: [2,2], ts_cv: [2,2], ts_vol_of_vol: [3,3],
    ts_mean_if: [3,3], ts_sum_if: [3,3], ts_count_if: [2,2], ts_bin: [3,3],
  }[name] || [1, 8];
  meta.minArgs = arity[0]; meta.maxArgs = arity[1];
  // window positions per operator (window/lag tunable args)
  const windowPos = {
    sma: [1], ts_mean: [1], ts_sum: [1], ts_median: [1], ts_min: [1], ts_max: [1], ts_range: [1], ts_mad: [1], ts_mean_abs_dev: [1],
    ts_quantile: [1], ts_rank: [1], ts_percentile: [1], ts_zscore: [1], ts_robust_z: [1], ts_deviation: [1], ts_deviation_pct: [1],
    ts_drawdown: [1], ts_max_drawdown: [1], ts_range_position: [1], ts_dist_high_pct: [1], ts_dist_low_pct: [1], ts_time_since_high: [1],
    ts_time_since_low: [1], ts_slope: [1], ts_r2: [1], ts_slope_pct: [1], ts_trend: [1], ts_cycle: [1], ts_residual: [1], ema: [1],
    ema_halflife: [1], wma: [1], ma_diff: [1, 2], ma_ratio: [1, 2], ts_highpass: [1], ts_lowpass: [1], ts_streak: [1], ts_run_length: [1],
    ts_direction_consistency: [1], ts_up_ratio: [1], ts_down_ratio: [1], ts_win_rate: [1], ts_autocorr: [1], rolling_corr: [2],
    rolling_cov: [2], rolling_beta: [2], rolling_alpha: [2], rolling_resid: [2], rolling_rank_corr: [2], corr_change: [2],
    conditional_corr: [3], lead_lag_best_lag: [2, 3], lead_lag_best_corr: [2, 3], ts_hp_trend: [1], ts_hp_cycle: [1],
    ts_seasonal_adjust: [1], ts_skew: [1], ts_kurt: [1], ts_cvar: [1], ts_hist_var: [1], ts_tail_contrib: [1], ts_jump_fraction: [1],
    ts_upside_std: [1], ts_downside_std: [1], ts_cv: [1], ts_vol_of_vol: [1, 2], ts_mean_if: [2], ts_sum_if: [2], ts_count_if: [1], ts_bin: [1],
  }[name] || [];
  meta.windowArgs = windowPos;
  if (name === 'ts_std' || name === 'ts_variance') { /* handled below */ }
  if (name === 'ts_autocorr') meta.lagArgs = [2];
  if (name === 'ts_rank' || name === 'ts_percentile') meta.formula = 'p=(#{x_k<x_t}+0.5*#{x_k=x_t})/w ∈ (0,1)';
  if (name === 'ts_quantile') meta.formula = 'linear-interpolated quantile (type 7) of trailing w values';
  if (name === 'ts_mad') meta.formula = 'median(|x_i - median(window)|)';
  if (name === 'ts_zscore') meta.formula = '(x_t - mean_w)/std_w, std ddof=1';
  if (name === 'ts_robust_z') meta.formula = '(x_t - median_w)/(1.4826*MAD_w)';
  if (name === 'ts_cvar') meta.formula = 'mean of worst floor(alpha*w) values (at least 1)';
  if (name === 'ts_hist_var') meta.formula = 'lower Alpha-quantile (linear interpolation)';
  if (name === 'ema') meta.formula = 'EMA alpha=2/(w+1); seed with SMA of first w consecutive finite observations in each run';
  if (name === 'ema_halflife') meta.formula = 'alpha=1-2^(-1/h); seed with first finite observation in each run';
  if (name === 'rolling_cov') meta.paramArgs = [3];
  if (name === 'ts_hp_trend' || name === 'ts_hp_cycle') meta.formula = 'trailing-window Hodrick-Prescott filter (lambda), causal rolling';
  if (name === 'ts_kalman') meta.formula = 'local-level Kalman filter; each finite run starts with state=x0, P=0; K=(P+q)/(P+q+r)';
  if (name === 'ts_holt') meta.formula = 'Holt level; each finite run starts with level=x0 and seeds trend=x1-x0 at second observation';
  if (name === 'ts_seasonal_adjust') meta.formula = 'x_t / mean(x_{t-k*period}, k>=1) - 1';
  if (name.startsWith('lead_lag_best_')) {
    const best = 'k* = argmax over |k|<=maxLag of |Pearson(a[t-w+1:t], b[t-w+1-k:t-k])|; ties: smaller |k| then smaller k';
    meta.formula = `${best}; return ${name.endsWith('_lag') ? 'k*' : 'signed Pearson at k*'}`;
  }
  const call = name === 'rolling_cov'
    ? ([x, y, w, ddof], ctx) => def.fn(x, y, w, ctx, ddof)
    : (args, ctx) => def.fn(...args, ctx);
  reg(name, 'time_series', call, meta);
}
reg('returns', 'time_series', (a, c) => timeseriesOps.returns.fn(a[0], c), { minArgs: 1, maxArgs: 1, formula: 'x_t/x_{t-1} - 1', semantics: 'simple return between adjacent observations at the input frequency' });
reg('ts_std', 'time_series', (a, c) => timeseriesOps.ts_std.fn(a[0], a[1], c, a.length > 2 ? a[2] : 1), { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: 'sqrt(var_w), ddof default 1', semantics: 'sample standard deviation ddof=1 unless ddof=0' });
reg('ts_variance', 'time_series', (a, c) => timeseriesOps.ts_variance.fn(a[0], a[1], c, a.length > 2 ? a[2] : 1), { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: 'sample variance ddof=1 unless ddof=0' });
reg('ts_var', 'time_series', (a, c) => timeseriesOps.ts_hist_var.fn(a[0], a[1], a[2], c), { minArgs: 3, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: 'alias of ts_hist_var; NOT variance (use ts_variance)' });
reg('ewma', 'time_series', (a, c) => timeseriesOps.ewma.fn(a[0], a[1], c), { minArgs: 2, maxArgs: 2, paramArgs: [1], formula: 'EWMA with given alpha; seed with first finite observation in each run' });

// ---------- cross-section ----------
const csMeta = {
  cs_mean: { minArgs: 1, maxArgs: 1 }, cs_sum: { minArgs: 1, maxArgs: 1 }, cs_median: { minArgs: 1, maxArgs: 1 },
  cs_min: { minArgs: 1, maxArgs: 1 }, cs_max: { minArgs: 1, maxArgs: 1 }, cs_range: { minArgs: 1, maxArgs: 1 },
  cs_quantile: { minArgs: 2, maxArgs: 2, paramArgs: [1] }, cs_std: { minArgs: 1, maxArgs: 2, paramArgs: [1] },
  cs_rank: { minArgs: 1, maxArgs: 1, formula: 'average ascending rank 1..n, NaN omitted' },
  cs_pct: { minArgs: 1, maxArgs: 1, formula: '(rank-1)/(n-1), n=1 -> 0.5' },
  cs_demean: { minArgs: 1, maxArgs: 1 }, cs_zscore: { minArgs: 1, maxArgs: 1, formula: '(x-mean)/std ddof=1' },
  cs_dispersion: { minArgs: 1, maxArgs: 1, formula: 'std(ddof=1)/|mean|' }, cs_iqr: { minArgs: 1, maxArgs: 1 },
  cs_high_low_spread: { minArgs: 2, maxArgs: 2, paramArgs: [1], formula: 'Q(1-p) - Q(p)' },
  cs_concentration: { minArgs: 1, maxArgs: 1, formula: 'HHI = sum (|x_i|/sum|x|)^2' },
  cs_breadth: { minArgs: 1, maxArgs: 1, formula: 'fraction x_i>0 among valid' },
  cs_top_contribution: { minArgs: 1, maxArgs: 2, paramArgs: [1], formula: 'share of sum|x| from top p fraction by |x|' },
  cs_tail_contribution: { minArgs: 1, maxArgs: 2, paramArgs: [1] },
  cs_group_demean: { minArgs: 2, maxArgs: 2 }, cs_group_zscore: { minArgs: 2, maxArgs: 2 }, cs_industry_neutral: { minArgs: 2, maxArgs: 2 },
  cs_rank_corr: { minArgs: 2, maxArgs: 2, requires: ['panel'], returns: 'per-date scalar broadcast to valid cells' },
  cs_resid: { minArgs: 2, maxArgs: 2, requires: ['panel'] }, cs_resid2: { minArgs: 3, maxArgs: 3, requires: ['panel'] },
};
for (const [name, def] of Object.entries(crossSectionOps)) {
  reg(name, 'cross_section', (args) => def.fn(...args), csMeta[name] || {});
}

// ---------- distribution / scale ----------
const distMeta = {
  signed_log: { minArgs: 1, maxArgs: 1, formula: 'sign(x)*ln(1+|x|)' },
  box_cox: { minArgs: 2, maxArgs: 2, paramArgs: [1], formula: '(x^lambda-1)/lambda; x<=0 -> NaN; lambda=0 -> ln x' },
  yeo_johnson: { minArgs: 2, maxArgs: 2, paramArgs: [1], formula: 'Yeo-Johnson power transform, defined on all reals' },
  normal_score: { minArgs: 1, maxArgs: 1, formula: 'Phi^{-1}(p), p in (0,1)' },
  probit: { minArgs: 1, maxArgs: 1, formula: 'Phi^{-1}(p)' }, norm_cdf: { minArgs: 1, maxArgs: 1, formula: 'Phi(x)' },
  zscore_fixed: { minArgs: 3, maxArgs: 3, paramArgs: [1, 2] }, bin_equal_width: { minArgs: 4, maxArgs: 4, paramArgs: [1, 2, 3] },
  cross_above: { minArgs: 2, maxArgs: 2, returns: '0/1 series' }, cross_below: { minArgs: 2, maxArgs: 2, returns: '0/1 series' },
};
for (const [name, def] of Object.entries(distributionOps)) {
  reg(name, 'distribution', (args) => def.fn(...args), distMeta[name] || {});
}
const scaleMeta = {
  ts_minmax: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: '(x-min_w)/(max_w-min_w), flat window -> 0.5' },
  ts_demean: { minArgs: 2, maxArgs: 2, windowArgs: [1] },
  winsorize_ts: { minArgs: 4, maxArgs: 4, windowArgs: [3], paramArgs: [1, 2], formula: 'clip x_t to [Q_lo(w), Q_hi(w)] trailing window' },
  winsorize_cs: { minArgs: 3, maxArgs: 3, paramArgs: [1, 2], requires: ['panel'], formula: 'clip each cross-section to [Q_lo, Q_hi]' },
  winsorize_mad_ts: { minArgs: 3, maxArgs: 3, windowArgs: [2], paramArgs: [1], formula: 'clip to median ± k*1.4826*MAD (trailing w)' },
  winsorize_mad_cs: { minArgs: 2, maxArgs: 2, paramArgs: [1], requires: ['panel'] },
  ts_normal_score: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'Phi^{-1}(ts_rank(x,w))' },
  orthogonality_resid: { minArgs: 3, maxArgs: 3, windowArgs: [2], formula: 'rolling OLS residual of y on x' },
  pca_score: { minArgs: 3, maxArgs: 12, variadic: true, windowArgs: [0], formula: 'first principal component score of standardized variables over trailing w (causal)' },
};
for (const [name, def] of Object.entries(scaleOps)) {
  reg(name, 'scale', (args, c) => def.fn(...args, c), scaleMeta[name] || {});
}
const combMeta = {
  weighted_sum: { minArgs: 4, maxArgs: 20, variadic: true, formula: 'Σ w_i x_i (weights not normalized)' },
  mean_multi: { minArgs: 3, maxArgs: 20, variadic: true, formula: 'equal-weight mean of series (strict NaN)' },
  sum_multi: { minArgs: 3, maxArgs: 20, variadic: true, formula: 'sum of series (strict NaN)' },
  mean_z: { minArgs: 3, maxArgs: 20, variadic: true, windowArgs: [0], formula: 'mean of rolling z-scores (strict NaN)' },
};
for (const [name, def] of Object.entries(combineOps)) {
  reg(name, 'combine', (args, c) => def.fn(...args, c), combMeta[name] || {});
}

// ---------- technical ----------
const techMeta = {
  true_range: { minArgs: 3, maxArgs: 3, formula: 'TR_t = max(H-L, |H-C_{t-1}|, |L-C_{t-1}|), TR_0=H_0-L_0' },
  atr: { minArgs: 4, maxArgs: 4, windowArgs: [3], formula: 'Wilder ATR seeded with SMA of first w consecutive finite TR in each run' },
  atr_sma: { minArgs: 4, maxArgs: 4, windowArgs: [3] },
  rsi: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'Wilder RSI: 100*avgGain/(avgGain+avgLoss); seed from w consecutive changes per run; both 0 -> 50' },
  rsi_sma: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'RSI with simple moving average of gains/losses' },
  cmo: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: '100*(Σgains-Σlosses)/(Σgains+Σlosses); both 0 -> 0' },
  stoch_k: { minArgs: 4, maxArgs: 4, windowArgs: [3], formula: '100*(C-L_w)/(H_w-L_w); flat range -> 50' },
  stoch_d: { minArgs: 5, maxArgs: 5, windowArgs: [3, 4], formula: 'SMA(stoch_k, smooth)' },
  williams_r: { minArgs: 4, maxArgs: 4, windowArgs: [3], formula: '-100*(H_w-C)/(H_w-L_w); flat -> -50' },
  cci: { minArgs: 4, maxArgs: 4, windowArgs: [3], formula: '(TP-SMA(TP))/(0.015*mean|TP-SMA(TP)|); mad=0 -> 0' },
  hist_vol: { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: 'sqrt(ann)*std(ln(C_t/C_{t-1}), w, ddof=1), ann default 252' },
  parkinson_vol: { minArgs: 3, maxArgs: 4, windowArgs: [2], paramArgs: [3], formula: 'sqrt(mean(ln(H/L)^2)/(4 ln2) * ann)' },
  garman_klass_vol: { minArgs: 5, maxArgs: 6, windowArgs: [4], paramArgs: [5], formula: 'sqrt(mean(0.5 ln(H/L)^2-(2ln2-1)ln(C/O)^2)*ann)' },
  boll_mid: { minArgs: 2, maxArgs: 2, windowArgs: [1] },
  boll_std: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'sample std ddof=1' },
  boll_upper: { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: 'SMA_w + k*std_w(ddof=1), k default 2' },
  boll_lower: { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2] },
  boll_bandwidth: { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: '2*k*sample_std/abs(SMA)' },
  boll_percent_b: { minArgs: 2, maxArgs: 3, windowArgs: [1], paramArgs: [2], formula: '(C-lower)/(upper-lower); width 0 -> 0.5' },
  keltner_mid: { minArgs: 5, maxArgs: 5, windowArgs: [3, 4] },
  keltner_upper: { minArgs: 5, maxArgs: 6, windowArgs: [3, 4], paramArgs: [5], formula: 'EMA(C, ema_w) + mult*ATR(atr_w)' },
  keltner_lower: { minArgs: 5, maxArgs: 6, windowArgs: [3, 4], paramArgs: [5] },
  vol_squeeze: { minArgs: 4, maxArgs: 5, windowArgs: [3], paramArgs: [4], formula: '1 if Bollinger bandwidth < Keltner width(k=mult), else 0' },
  obv: { minArgs: 2, maxArgs: 2, formula: 'OBV_0=V_0; OBV_t=OBV_{t-1}+sign(C_t-C_{t-1})*V_t' },
  ad_line: { minArgs: 4, maxArgs: 4, formula: 'Σ CLV*V, CLV=((C-L)-(H-C))/(H-L), range 0 -> 0' },
  cmf: { minArgs: 5, maxArgs: 5, windowArgs: [4], formula: 'ΣMFV_w / ΣV_w' },
  mfi: { minArgs: 5, maxArgs: 5, windowArgs: [4], formula: '100*ΣposMF/(ΣposMF+ΣnegMF) over w changes; tie->50' },
  vwap_rolling: { minArgs: 5, maxArgs: 5, windowArgs: [4], formula: 'Σ TP*V / ΣV over trailing w' },
  volume_oscillator: { minArgs: 3, maxArgs: 3, windowArgs: [1, 2], formula: '100*(SMA_fast(V)-SMA_slow(V))/SMA_slow(V)' },
  price_volume_corr: { minArgs: 3, maxArgs: 3, windowArgs: [2] },
  price_oi_corr: { minArgs: 3, maxArgs: 3, windowArgs: [2] },
  oi_change: { minArgs: 2, maxArgs: 2, lagArgs: [1] }, oi_pct_change: { minArgs: 2, maxArgs: 2, lagArgs: [1] },
  macd_line: { minArgs: 3, maxArgs: 3, windowArgs: [1, 2], formula: 'EMA_fast(C) - EMA_slow(C)' },
  macd_signal: { minArgs: 4, maxArgs: 4, windowArgs: [1, 2, 3], formula: 'EMA_signal(macd_line)' },
  macd_hist: { minArgs: 4, maxArgs: 4, windowArgs: [1, 2, 3], formula: 'macd_line - macd_signal' },
  ma_cross_up: { minArgs: 3, maxArgs: 3, windowArgs: [1, 2], returns: '0/1 series' },
  ma_cross_down: { minArgs: 3, maxArgs: 3, windowArgs: [1, 2], returns: '0/1 series' },
  ma_bull_stack: { minArgs: 4, maxArgs: 4, windowArgs: [1, 2, 3] },
  trix: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: '100*(EMA3_t/EMA3_{t-1}-1)' },
  tsi: { minArgs: 3, maxArgs: 3, windowArgs: [1, 2] },
  momentum: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'C_t/C_{t-w}-1' },
  mom_accel: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'mom(w)_t - mom(w)_{t-w}' },
  donchian_high: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'max(H, trailing w incl current)' },
  donchian_low: { minArgs: 2, maxArgs: 2, windowArgs: [1] },
  donchian_mid: { minArgs: 3, maxArgs: 3, windowArgs: [2] },
  donchian_position: { minArgs: 4, maxArgs: 4, windowArgs: [3] },
  breakout_up: { minArgs: 2, maxArgs: 2, windowArgs: [1], formula: 'x_t > max(x_{t-w..t-1})', returns: '0/1 series' },
  breakout_down: { minArgs: 2, maxArgs: 2, windowArgs: [1] },
  false_breakout_up: { minArgs: 3, maxArgs: 3, windowArgs: [1], lagArgs: [2], formula: '1 if an up-breakout in last k bars is undercut now' },
  false_breakout_down: { minArgs: 3, maxArgs: 3, windowArgs: [1], lagArgs: [2] },
  bearish_divergence: { minArgs: 3, maxArgs: 3, windowArgs: [2], formula: 'max(price,recent w) > max(price,prev w) and max(ind,recent w) < max(ind,prev w)' },
  bullish_divergence: { minArgs: 3, maxArgs: 3, windowArgs: [2], formula: 'min(price,recent w) < min(price,prev w) and min(ind,recent w) > min(ind,prev w)' },
  adx: { minArgs: 4, maxArgs: 4, windowArgs: [3] }, plus_di: { minArgs: 4, maxArgs: 4, windowArgs: [3] }, minus_di: { minArgs: 4, maxArgs: 4, windowArgs: [3] },
  aroon_up: { minArgs: 2, maxArgs: 2, windowArgs: [1] }, aroon_down: { minArgs: 2, maxArgs: 2, windowArgs: [1] },
};
for (const [name, def] of Object.entries(technicalOps)) {
  const m = techMeta[name] || {};
  reg(name, 'technical', (args, c) => def.fn(...args, c), { minArgs: 1, maxArgs: 8, ...m });
}
// fix optional-arg technical wrappers where ctx placement would break
const techFix = {
  hist_vol: { fn: (a, c) => technicalOps.hist_vol.fn(a[0], a[1], a.length > 2 ? a[2] : 252, c), meta: techMeta.hist_vol },
  parkinson_vol: { fn: (a, c) => technicalOps.parkinson_vol.fn(a[0], a[1], a[2], a.length > 3 ? a[3] : 252, c), meta: techMeta.parkinson_vol },
  garman_klass_vol: { fn: (a, c) => technicalOps.garman_klass_vol.fn(a[0], a[1], a[2], a[3], a[4], a.length > 5 ? a[5] : 252, c), meta: techMeta.garman_klass_vol },
  boll_upper: { fn: (a, c) => technicalOps.boll_upper.fn(a[0], a[1], a.length > 2 ? a[2] : 2, c), meta: techMeta.boll_upper },
  boll_lower: { fn: (a, c) => technicalOps.boll_lower.fn(a[0], a[1], a.length > 2 ? a[2] : 2, c), meta: techMeta.boll_lower },
  boll_bandwidth: { fn: (a, c) => technicalOps.boll_bandwidth.fn(a[0], a[1], a.length > 2 ? a[2] : 2, c), meta: techMeta.boll_bandwidth },
  boll_percent_b: { fn: (a, c) => technicalOps.boll_percent_b.fn(a[0], a[1], a.length > 2 ? a[2] : 2, c), meta: techMeta.boll_percent_b },
  keltner_upper: { fn: (a, c) => technicalOps.keltner_upper.fn(a[0], a[1], a[2], a[3], a[4], a.length > 5 ? a[5] : 2, c), meta: techMeta.keltner_upper },
  keltner_lower: { fn: (a, c) => technicalOps.keltner_lower.fn(a[0], a[1], a[2], a[3], a[4], a.length > 5 ? a[5] : 2, c), meta: techMeta.keltner_lower },
  vol_squeeze: { fn: (a, c) => technicalOps.vol_squeeze.fn(a[0], a[1], a[2], a[3], a.length > 4 ? a[4] : 2, c), meta: techMeta.vol_squeeze },
};
for (const [name, fix] of Object.entries(techFix)) {
  OPS.delete(name);
  reg(name, 'technical', fix.fn, { ...fix.meta });
}

// -------- metadata completion for handbook --------
const FORMULA_PATCH = {
  floor: 'floor(x)', ceil: 'ceil(x)', exp: 'e^x', log10: 'log10(x), x>0', log2: 'log2(x), x>0', sqrt: 'sqrt(x), x>=0', cbrt: 'cbrt(x)',
  tanh: 'tanh(x)', sinh: 'sinh(x)', cosh: 'cosh(x)', pow: 'x^y (real branch only)', safe_div: 'x/y (y=0 -> NaN)',
  gt: 'a>b ? 1:0', ge: 'a>=b ? 1:0', lt: 'a<b ? 1:0', le: 'a<=b ? 1:0', eq: 'a==b ? 1:0', ne: 'a!=b ? 1:0',
  and: '(a!=0 && b!=0) ? 1:0', or: '(a!=0 || b!=0) ? 1:0', not: 'a==0 ? 1:0', isnan: 'isnan(x) ? 1:0', isfinite: 'isfinite(x) ? 1:0',
  sma: 'mean(x_{t-w+1..t})', ts_mean: 'mean(x_{t-w+1..t})', ts_sum: 'sum(x_{t-w+1..t})', ts_median: 'median(x_{t-w+1..t})',
  ts_min: 'min(x_{t-w+1..t})', ts_max: 'max(x_{t-w+1..t})', ts_range: 'max-min over trailing w',
  ts_mean_abs_dev: 'mean(|x_i-mean_w|) over trailing w', ts_deviation: 'x_t - mean_w', ts_deviation_pct: 'x_t/mean_w - 1',
  ts_drawdown: 'x_t/max_w - 1', ts_max_drawdown: 'min over window of (x_j/running_max_j - 1), requires positive',
  ts_range_position: '(x_t-min_w)/(max_w-min_w), flat->0.5', ts_dist_high_pct: 'x_t/max_w - 1', ts_dist_low_pct: 'x_t/min_w - 1',
  ts_time_since_high: 'bars since argmax over trailing w', ts_time_since_low: 'bars since argmin over trailing w',
  ts_slope: 'OLS slope of x on time index 0..w-1 over trailing w', ts_r2: 'OLS R² over trailing w; constant series -> 0',
  ts_slope_pct: 'ts_slope * (w-1) / mean_w', ts_trend: 'fitted current value of rolling linear trend',
  ts_cycle: 'x_t - ts_trend(x,w)', ts_residual: 'x_t - fitted rolling linear trend value',
  wma: 'weighted mean with weights 1..w (latest weight w)', ma_diff: 'SMA(x,fast)-SMA(x,slow)', ma_ratio: 'SMA(x,fast)/SMA(x,slow)',
  ts_highpass: 'x_t - SMA_w', ts_lowpass: 'SMA_w', ts_streak: 'signed run length of consecutive same-sign 1-step changes, capped at w',
  ts_run_length: 'alias of ts_streak', ts_direction_consistency: 'fraction of consecutive nonzero diffs sharing same sign, over last w diffs',
  ts_up_ratio: 'fraction of positive 1-step diffs among nonzero diffs over last w diffs; flat->0.5', ts_down_ratio: '1 - ts_up_ratio',
  ts_win_rate: 'fraction of values > 0 in trailing w', ts_autocorr: 'corr(x_t, x_{t-lag}) over trailing w overlapping pairs',
  rolling_corr: 'Pearson corr of trailing w pairs; zero variance -> NaN', rolling_cov: 'covariance over trailing w observation pairs; divisor w-ddof, ddof=0 or 1 (default 1)',
  rolling_beta: 'OLS slope of y on x over trailing w', rolling_alpha: 'OLS intercept of y on x over trailing w',
  rolling_resid: 'y_t - (alpha + beta x_t) from trailing w OLS', rolling_rank_corr: 'Spearman corr of trailing w pairs',
  corr_change: 'rolling_corr_w(t) - rolling_corr_w(t-w)', conditional_corr: 'corr(a,b) over trailing w bars where cond>0',
  cal_lag: 'last observation on or before date shifted back n months, preserving month-end and clamping invalid day numbers',
  cal_diff: 'x_t - cal_lag(x, n)', cal_pct_change: 'x_t/cal_lag(x,n) - 1', cal_yoy: 'cal_pct_change(x,12)',
  ts_skew: 'adjusted Fisher-Pearson sample skewness over trailing w (n>=3)', ts_kurt: 'sample excess kurtosis G2 over trailing w (n>=4)',
  ts_tail_contrib: 'sum of largest q fraction of |x| / sum|x| over trailing w',
  ts_jump_fraction: 'fraction |x-mean| > z*std(ddof=1) over trailing w',
  ts_upside_std: 'sqrt(mean(max(x,0)^2)) over trailing w', ts_downside_std: 'sqrt(mean(min(x,0)^2)) over trailing w',
  ts_cv: 'std(ddof=1)/|mean| over trailing w', ts_vol_of_vol: 'std(ddof=1) of rolling std(w1) over trailing w2',
  ts_mean_if: 'mean of x over trailing w where cond!=0; NaN if none or any missing', ts_sum_if: 'sum of x over trailing w where cond!=0',
  ts_count_if: 'count of cond!=0 over trailing w', ts_bin: 'equal-frequency bin 0..k-1 via trailing w quantiles (strict > thresholds)',
  ts_demean: 'x_t - mean_w', winsorize_mad_cs: 'clip cross-section to median ± k*1.4826*MAD',
  atr_sma: 'SMA_w(true range)', boll_mid: 'SMA_w(close)', keltner_mid: 'EMA(close, ema_w)',
  price_volume_corr: 'rolling Pearson corr(close, volume) over w', price_oi_corr: 'rolling Pearson corr(close, oi) over w',
  oi_change: 'oi_t - oi_{t-lag}', oi_pct_change: 'oi_t/oi_{t-lag} - 1',
  ma_cross_up: '1 if fast MA crosses above slow MA today and was <= yesterday', ma_cross_down: '1 if fast MA crosses below slow MA today',
  ma_bull_stack: '1 if MA_w1 > MA_w2 > MA_w3', tsi: '100*EMA_short(EMA_long(pct_change))/EMA_short(EMA_long(|pct_change|))',
  donchian_low: 'min(low, trailing w incl current)', donchian_mid: '(donchian_high+donchian_low)/2',
  donchian_position: '(close - low_w)/(high_w - low_w) over trailing w; flat->0.5',
  breakout_down: 'x_t < min(x_{t-w..t-1})', false_breakout_down: '1 if down-breakout in last k bars later reclaimed above breakout level',
  adx: 'Wilder ADX(w): DX=100|+DI--DI|/(+DI+-DI), ADX=Wilder mean of DX', plus_di: '100*Wilder(+DM)/Wilder(TR)', minus_di: '100*Wilder(-DM)/Wilder(TR)',
  aroon_up: '100*(w-1 - bars since highest high)/(w-1)', aroon_down: '100*(w-1 - bars since lowest low)/(w-1)',
  boll_lower: 'SMA_w - k*std_w(ddof=1)', keltner_lower: 'EMA(close,ema_w) - mult*ATR(atr_w)',
  cs_mean: 'cross-section mean (NaN omitted)', cs_sum: 'cross-section sum', cs_median: 'cross-section median', cs_min: 'cross-section min',
  cs_max: 'cross-section max', cs_range: 'cross-section max-min', cs_quantile: 'cross-section linear quantile q', cs_std: 'cross-section std ddof=1',
  cs_demean: 'x - cross-section mean', cs_iqr: 'cross-section Q75-Q25', cs_tail_contribution: 'share of sum|x| from top p |x|',
  cs_group_demean: 'demean within group per date', cs_group_zscore: 'z-score within group per date', cs_industry_neutral: 'alias group demean',
  cs_rank_corr: 'per-date Spearman rank corr across entities', cs_resid: 'per-date OLS residual of y on x (with intercept)',
  cs_resid2: 'per-date OLS residual of y on x1,x2 (with intercept)', zscore_fixed: '(x-mu)/sigma (sigma>0)', bin_equal_width: 'floor((x-lo)/(hi-lo)*k) clipped 0..k-1',
  cross_above: '1 if a_t>b_t and a_{t-1}<=b_{t-1}; t=0 ->0', cross_below: '1 if a_t<b_t and a_{t-1}>=b_{t-1}; t=0 ->0',
};
for (const o of OPS.values()) {
  if (!o.formula && FORMULA_PATCH[o.name]) o.formula = FORMULA_PATCH[o.name];
}


// Structural lag / parameter corrections (window validation should not reject structural lags)
for (const [nm, win, lag, param] of [
  ['delay', [], [1], []], ['diff', [], [1], []], ['diff2', [], [1], []],
  ['yoy', [], [1], []], ['yoy_of_yoy', [], [1], []],
  ['pct_change', [1], [], []], ['roc', [1], [], []],
  ['ema_halflife', [], [], [1]], ['total_return', [1], [], []],
  ['cagr', [1], [], [2]], ['ts_std', [1], [], [2]], ['ts_variance', [1], [], [2]],
]) {
  const o = OPS.get(nm);
  if (o) { o.windowArgs = win; o.lagArgs = lag; o.paramArgs = param; }
}

const AUXILIARY = new Map(['sin', 'cos'].map(name => [name, {
  name, category: 'base', minArgs: 1, maxArgs: 1, windowArgs: [], lagArgs: [], paramArgs: [], requires: [],
  formula: `${name}(x) in radians`, fn: ([x]) => mapUnary(x, v => numOut(Math[name](v))),
}]));
for (const op of [...OPS.values(), ...AUXILIARY.values()]) {
  Object.assign(op, operatorContract(op));
  if (AUXILIARY.has(op.name)) op.implementation.module = 'oplib/src/ops/registry.mjs';
  if (op.name === 'weighted_sum') op.argumentPattern = 'pairs';
  op.expand = expansionRules.get(op.name);
  if (op.expand) op.expansionRule = { ...op.expansionRule, status: 'complete', reason: null, rule: op.name };
  op.aliases = [...FUNCTION_ALIASES].filter(([, target]) => target === op.name).map(([alias]) => alias);
  const kernel = op.fn;
  op.fn = (args, ctx) => {
    validateParameters(op, i => args[i]);
    return kernel(args, ctx);
  };
}
export const canonicalOperator = name => FUNCTION_ALIASES.get(name) ?? name;
export function resolveOperator(name) {
  const canonical = canonicalOperator(name);
  return OPS.get(canonical) ?? AUXILIARY.get(canonical);
}
export { OPS };
export const OP_NAMES = () => [...OPS.keys()].sort();
export function getCatalog() {
  return [...OPS.values()].map(({ fn, expand, ...contract }) => contract);
}
export const getAuxiliaryCatalog = () => [...AUXILIARY.values()].map(({ fn, expand, ...contract }) => contract);
