import { OplibError } from '../errors.mjs';

const names = text => new Set(text.split(/\s+/).filter(Boolean));
const relative = names('delay diff diff2 pct_change roc yoy yoy_of_yoy cagr total_return returns oi_change oi_pct_change momentum mom_accel');
const adjacentWindow = names('ts_streak ts_run_length ts_direction_consistency ts_up_ratio ts_down_ratio rsi rsi_sma cmo mfi hist_vol breakout_up breakout_down');
const recursive = names('ema ema_halflife ewma ts_kalman ts_holt atr rsi adx plus_di minus_di macd_line macd_signal macd_hist trix tsi keltner_mid keltner_upper keltner_lower vol_squeeze');
const cumulative = names('ad_line obv');
const crossShape = names('cs_mean cs_sum cs_median cs_min cs_max cs_range cs_std cs_dispersion cs_iqr cs_quantile cs_high_low_spread cs_concentration cs_breadth cs_top_contribution cs_tail_contribution cs_rank_corr');
const stablePrimitives = new Map([
  ['log1p', 'ln(1+x) in real arithmetic; use Math.log1p to preserve small increments'],
  ['pow', 'positive base: exp(y*ln(x)); zero and negative integer powers evaluated on the real branch'],
  ['sqrt', 'positive x: exp(ln(x)/2); explicit zero case'],
  ['cbrt', 'signed real cube root; zero and negative real inputs supported'],
  ['log10', 'ln(x)/ln(10) in real arithmetic'],
  ['log2', 'ln(x)/ln(2) in real arithmetic'],
]);
const scalar = (index, properties = {}) => ({ index, type: 'scalar', ...properties });
const integer = (index, min, properties = {}) => scalar(index, { integer: true, min, ...properties });
const windows = (list, min) => Object.fromEntries(list.split(' ').map(name => [name, { 1: integer(1, min) }]));
const explicit = {
  ...windows('ts_variance ts_std ts_zscore ts_robust_z ts_mad ts_cv ts_slope ts_r2 ts_slope_pct ts_trend ts_cycle ts_residual ts_seasonal_adjust ts_direction_consistency rsi rsi_sma cmo boll_std boll_bandwidth boll_percent_b', 2),
  ...windows('ts_kurt ts_hp_trend ts_hp_cycle', 4),
  round: { 1: integer(1, -308, { max: 308, default: 0 }) },
  zscore_fixed: { 2: scalar(2, { min: 0, minExclusive: true }) },
  delay: { 1: integer(1, 0, { default: 1, unit: 'observation_intervals' }) },
  diff: { 1: integer(1, 0, { default: 1, unit: 'observation_intervals' }) },
  diff2: { 1: integer(1, 0, { default: 1, unit: 'observation_intervals' }) },
  pct_change: { 1: integer(1, 1, { default: 1, unit: 'observation_intervals' }) },
  roc: { 1: integer(1, 1, { default: 1, unit: 'observation_intervals' }) },
  yoy: { 1: integer(1, 1, { default: 12, unit: 'observation_intervals' }) },
  yoy_of_yoy: { 1: integer(1, 1, { default: 12, unit: 'observation_intervals' }) },
  total_return: { 1: integer(1, 1, { unit: 'observation_intervals' }) },
  cagr: { 1: integer(1, 2, { unit: 'observation_intervals' }), 2: scalar(2, { min: 0, minExclusive: true, default: 252 }) },
  cal_lag: { 1: integer(1, 1, { unit: 'calendar_months' }) },
  cal_diff: { 1: integer(1, 1, { unit: 'calendar_months' }) },
  cal_pct_change: { 1: integer(1, 1, { unit: 'calendar_months' }) },
  cal_yoy: { 1: integer(1, 12, { max: 12, unit: 'calendar_months' }) },
  ema: { 1: integer(1, 1, { unit: 'recurrence_seed_observations' }) },
  ema_halflife: { 1: scalar(1, { min: 0, minExclusive: true, unit: 'half_life_observations' }) },
  ewma: { 1: scalar(1, { min: 0, minExclusive: true, max: 1 }) },
  ts_holt: { 1: scalar(1, { min: 0, minExclusive: true, max: 1 }), 2: scalar(2, { min: 0, max: 1, maxExclusive: true }) },
  ts_kalman: { 1: scalar(1, { min: 0 }), 2: scalar(2, { min: 0, minExclusive: true }) },
  ts_quantile: { 2: scalar(2, { min: 0, max: 1 }) },
  cs_quantile: { 1: scalar(1, { min: 0, max: 1 }) },
  cs_high_low_spread: { 1: scalar(1, { min: 0, minExclusive: true, max: 0.5 }) },
  winsorize_ts: { 1: scalar(1, { min: 0, max: 1, atMostArgument: 2 }), 2: scalar(2, { min: 0, max: 1 }) },
  clip: { 1: scalar(1, { atMostArgument: 2 }), 2: scalar(2) },
  cs_std: { 1: integer(1, 0, { max: 1, default: 1 }) },
  ts_cvar: { 1: integer(1, 2), 2: scalar(2, { min: 0, max: 1, minExclusive: true }) },
  ts_hist_var: { 1: integer(1, 2), 2: scalar(2, { min: 0, max: 1, minExclusive: true }) },
  ts_var: { 1: integer(1, 2), 2: scalar(2, { min: 0, max: 1, minExclusive: true }) },
  ts_bin: { 1: integer(1, 2), 2: integer(2, 2) },
  macd_line: { 1: integer(1, 1, { lessThanArgument: 2 }) },
  macd_signal: { 1: integer(1, 1, { lessThanArgument: 2 }) },
  macd_hist: { 1: integer(1, 1, { lessThanArgument: 2 }) },
  oi_change: { 1: integer(1, 1) },
  oi_pct_change: { 1: integer(1, 1) },
  boll_upper: { 1: integer(1, 2), 2: scalar(2, { min: 0, default: 2 }) },
  boll_lower: { 1: integer(1, 2), 2: scalar(2, { min: 0, default: 2 }) },
  hist_vol: { 1: integer(1, 2), 2: scalar(2, { min: 0, minExclusive: true, default: 252 }) },
  ts_skew: { 1: integer(1, 3) },
  ts_jump_fraction: { 1: integer(1, 3), 2: scalar(2, { min: 0 }) },
  ts_autocorr: { 1: integer(1, 3), 2: integer(2, 1, { unit: 'observation_intervals', lessThanArgument: 1 }) },
  rolling_cov: { 3: integer(3, 0, { max: 1, default: 1 }) },
  rolling_corr: { 2: integer(2, 2) },
  rolling_beta: { 2: integer(2, 2) },
  rolling_alpha: { 2: integer(2, 2) },
  rolling_resid: { 2: integer(2, 2) },
  orthogonality_resid: { 2: integer(2, 2) },
  price_volume_corr: { 2: integer(2, 2) },
  price_oi_corr: { 2: integer(2, 2) },
  ts_vol_of_vol: { 1: integer(1, 2), 2: integer(2, 2) },
  ts_upside_std: { 1: integer(1, 2) },
  ts_downside_std: { 1: integer(1, 2) },
  rolling_rank_corr: { 2: integer(2, 3) },
  lead_lag_best_lag: { 2: integer(2, 3), 3: integer(3, 1, { lessThanArgument: 2, unit: 'observation_intervals' }) },
  lead_lag_best_corr: { 2: integer(2, 3), 3: integer(3, 1, { lessThanArgument: 2, unit: 'observation_intervals' }) },
};
for (const name of ['ts_std', 'ts_variance']) explicit[name][2] = integer(2, 0, { max: 1, default: 1 });

const historical = {
  ts_autocorr: 'w with at least 2 overlapping pairs', ts_seasonal_adjust: 'period+1',
  corr_change: '2*w', ts_vol_of_vol: 'w1+w2-1',
  stoch_d: 'w+smooth-1', trix: '3*w-1', tsi: 'long+short',
  mom_accel: '2*w+1', diff2: '2*k+1', yoy_of_yoy: '2*k+1',
  macd_line: 'max(fast,slow)', macd_signal: 'max(fast,slow)+signal-1',
  macd_hist: 'max(fast,slow)+signal-1', ma_cross_up: 'max(fast,slow)+1',
  ma_cross_down: 'max(fast,slow)+1', ma_bull_stack: 'max(w1,w2,w3)',
  ma_diff: 'max(fast,slow)', ma_ratio: 'max(fast,slow)',
  volume_oscillator: 'max(fast,slow)', keltner_mid: 'ema_w',
  keltner_upper: 'max(ema_w,atr_w)', keltner_lower: 'max(ema_w,atr_w)',
  adx: '2*w', plus_di: 'w+1', minus_di: 'w+1', ts_streak: '2; capped at w changes', ts_run_length: '2; capped at w changes',
  false_breakout_up: 'w+1', false_breakout_down: 'w+1',
  bearish_divergence: '2*w', bullish_divergence: '2*w', cross_above: '2', cross_below: '2',
  true_range: '1 at t=0; 2 otherwise', returns: '2', ts_holt: '1 for level; 2 for trend',
};
const modules = {
  base: 'core', cross_section: 'crosssection', distribution: 'crosssection',
  time_series: 'timeseries', technical: 'technical', scale: 'scale', combine: 'scale',
};

function referenceImplementation(name, category) {
  const header = 'oplib/python/quant_oplib/';
  if (['norm_cdf', 'normal_score', 'probit'].includes(name)) {
    return { module: `${header}certification_special.py`, kernel: 'normal_value', dispatch: 'normal', operation: name };
  }
  if (category === 'cross_section' || ['winsorize_cs', 'winsorize_mad_cs'].includes(name)) {
    return { module: `${header}certification_series.py`, kernel: 'evaluate_cross_section', dispatch: 'cross_section', operation: name };
  }
  if (category === 'base' || (category === 'distribution' && !name.startsWith('cross_'))) {
    return { module: `${header}certification_reference.py`, kernel: 'point_op', dispatch: 'point', operation: name };
  }
  if (category === 'combine' && name !== 'mean_z') {
    return { module: `${header}certification_reference.py`, kernel: 'ReferenceGraph.combine', dispatch: 'combine', operation: name };
  }
  return { module: `${header}certification_series.py`, kernel: 'evaluate_series', dispatch: 'series', operation: name };
}

export function operatorContract(op) {
  const { name, category, windowArgs, lagArgs, paramArgs, requires } = op;
  const calendar = name.startsWith('cal_');
  const bilateral = name.startsWith('lead_lag_best_');
  const stateful = recursive.has(name);
  const variadicScalars = name === 'weighted_sum' ? Array.from({ length: op.maxArgs / 2 }, (_, i) => scalar(2 * i + 1)) : [];
  const parameterConstraints = Object.values({
    ...Object.fromEntries(windowArgs.map(i => [i, integer(i, 1, { unit: adjacentWindow.has(name) ? 'adjacent_changes' : relative.has(name) ? 'observation_intervals' : 'observations' })])),
    ...Object.fromEntries(lagArgs.map(i => [i, integer(i, 0, { literal: true, unit: 'observation_intervals' })])),
    ...Object.fromEntries(paramArgs.map(i => [i, scalar(i)])),
    ...explicit[name],
  }).map(rule => ({ ...rule, ...(lagArgs.includes(rule.index) ? { literal: true } : {}) })).concat(variadicScalars);
  const firstWindow = windowArgs.length === 1 ? 'w' : null;
  const minimum = historical[name] ?? (bilateral ? 'w+maxLag' : calendar ? null
    : relative.has(name) ? 'k+1' : adjacentWindow.has(name) ? 'w+1'
      : firstWindow ?? (stateful ? '1' : windowArgs.length ? null : '1'));
  return {
    parameterTypes: {
      default: 'numeric scalar, vector [T] or panel [T,N]',
      overrides: parameterConstraints.map(({ index, type, integer: whole }) => ({ index, type: whole ? 'integer' : type })),
      ...(name === 'weighted_sum' ? { variadic: 'alternating value, scalar weight' } : {}),
    },
    parameterConstraints,
    inputShape: requires.includes('panel') ? 'panel [T,N] with scalar parameters' : 'scalar or aligned [T] / [T,N]; governed by candidate shape checks',
    outputShape: crossShape.has(name) ? '[T]' : 'rows [T] or panel [T,N]',
    timeIndexRule: { kind: calendar ? 'calendar_months' : bilateral ? 'signed_observation_intervals' : name === 'ema_halflife' ? 'half_life_observations' : stateful ? 'recurrence' : category === 'cross_section' ? 'same_observation' : relative.has(name) ? 'observation_intervals' : adjacentWindow.has(name) ? 'adjacent_changes' : minimum !== '1' ? 'observation_window' : 'same_observation' },
    lookbackRule: { minimumObservations: minimum, futureRows: bilateral ? 'maxLag' : 0,
      ...(calendar ? { target: 'last observation <= month-end-preserving shifted date' } : {}),
      ...(bilateral ? { minOffset: '1-w-maxLag', maxOffset: 'maxLag', boundary: 'full bilateral search' } : {}),
      ...(name.startsWith('false_breakout_') ? { maximumObservations: 'w+k' } : {}),
      ...(stateful || cumulative.has(name) ? { history: cumulative.has(name) ? 'since sequence start' : 'since initialization of active state' } : {}) },
    availabilityRule: { kind: bilateral ? 'bilateral_search' : name === 'ifelse' ? 'active_branch' : 'latest_used_input', enforcement: 'independent reference and decision_at' },
    initializationRule: stateful ? { kind: ['ema_halflife','ewma','ts_kalman','ts_holt'].includes(name) ? 'first_finite_observation' : 'contiguous_seed', formula: op.formula } : { kind: cumulative.has(name) ? 'kernel_initial_state' : 'stateless' },
    missingValueRule: { kind: stateful ? 'reset_and_reseed' : ['ifelse','isnan','isfinite','nan_to_num'].includes(name) ? 'explicit_branch' : category === 'cross_section' ? 'kernel_valid_entity_mask' : 'kernel_missing_rule' },
    domainRule: { kind: 'kernel', detail: op.edge || op.formula },
    boundaryRule: { kind: 'kernel', detail: op.edge || null, ...(minimum === null || minimum !== '1' ? { warmup: 'NaN until dependencies are available' } : {}) },
    expansionRule: { status: 'unexpanded', reason: unexpandedReason(name, category), ...(stablePrimitives.has(name) ? { identity: stablePrimitives.get(name) } : {}) },
    implementation: { module: `oplib/src/ops/${modules[category]}.mjs`, kernel: name },
    referenceImplementation: referenceImplementation(name, category),
    precisionRule: { kind: 'independent_interval', budget: 'CertificationPolicy', atol: '1e-12', rtol: '1e-10' },
  };
}

function unexpandedReason(name, category) {
  if (name === 'pca_score') return 'Needs an eigensolver with explicit pivot, termination, eigenvalue separation and sign rules.';
  if (name === 'cs_resid2' || name.startsWith('ts_hp_')) return 'Needs a matrix solve with explicit pivot selection, singularity limits and residual evidence.';
  if (name.startsWith('lead_lag_')) return 'Needs a signed search with explicit pair filtering, tie rules and future availability for every trial.';
  if (['normal_score', 'probit', 'norm_cdf', 'ts_normal_score'].includes(name)) return 'Needs a bounded approximation or inversion with tail error evidence.';
  if (recursive.has(name) || cumulative.has(name)) return 'Multi-state seed, reset and transition rules have not been verified in the expression runtime.';
  if (category === 'cross_section') return 'Panel rule still needs verified multi-column masking, ranking or grouping.';
  return 'The candidate and independent reference run this operator; expression-level equivalence has not been established.';
}

export function validateParameters(def, valueAt) {
  const valid = rule => {
    const value = valueAt(rule.index);
    if (value === undefined) return true;
    const limit = rule.lessThanArgument === undefined ? undefined : valueAt(rule.lessThanArgument);
    const inclusiveLimit = rule.atMostArgument === undefined ? undefined : valueAt(rule.atMostArgument);
    return typeof value === 'number' && Number.isFinite(value)
      && (!rule.integer || Number.isInteger(value))
      && (rule.min === undefined || (rule.minExclusive ? value > rule.min : value >= rule.min))
      && (rule.max === undefined || (rule.maxExclusive ? value < rule.max : value <= rule.max))
      && (limit === undefined || value < limit)
      && (inclusiveLimit === undefined || value <= inclusiveLimit);
  };
  for (const rule of def.parameterConstraints ?? []) {
    if (valid(rule)) continue;
    const constraints = [
      rule.integer ? 'integer' : 'finite scalar',
      rule.min !== undefined && `${rule.minExclusive ? '>' : '>='} ${rule.min}`,
      rule.max !== undefined && `${rule.maxExclusive ? '<' : '<='} ${rule.max}`,
      rule.lessThanArgument !== undefined && `< argument #${rule.lessThanArgument + 1}`,
      rule.atMostArgument !== undefined && `<= argument #${rule.atMostArgument + 1}`,
    ].filter(Boolean).join(', ');
    const code = rule.literal ? 'E_BAD_LAG' : def.windowArgs.includes(rule.index) && rule.lessThanArgument === undefined ? 'E_BAD_WINDOW' : 'E_BAD_ARG';
    const role = code === 'E_BAD_WINDOW' ? 'window' : 'argument';
    throw new OplibError(code, `${def.name} ${role} #${rule.index + 1} requires ${constraints}`);
  }
}
