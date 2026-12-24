// Deterministic configuration/data schema and fixed field-alias mapping for the
// unified backtest module. Aliases are resolved once by explicit tables below;
// no model decides what a field name means at runtime.

export const BACKTEST_SCHEMA_VERSION = '1.0.0';

export const CONFIG_FIELD_ALIASES = Object.freeze({
  regime: ['regime', 'trading', 'tradingSystem', 'tradingSystems'],
  benchmark: ['benchmark', 'benchmarkSystem', 'benchmarkDefinition'],
  evaluation: ['evaluation', 'eval', 'evaluationDefinition'],
  metrics: ['metrics', 'metricIds', 'metric_ids', 'indicators'],
  data: ['data', 'dataset', 'columns'],
  id: ['id', 'strategyId', 'strategy_id'],
});

export const REGIME_MODULE_ALIASES = Object.freeze({
  position: ['position', 'positionRegime', 'position_regime', 'positionType', 'position_type'],
  execution: ['execution', 'executionRegime', 'execution_regime', 'fill', 'timing'],
  rebalance: ['rebalance', 'rebalanceRegime', 'rebalance_regime', 'rebalanceFrequency', 'rebalance_frequency'],
  cost: ['cost', 'costRegime', 'cost_regime', 'costModel', 'cost_model'],
  cash: ['cash', 'cashRegime', 'cash_regime', 'cashModel', 'cash_model'],
  end: ['end', 'endRegime', 'end_regime', 'endTreatment', 'end_treatment'],
});

export const DATA_FIELD_ALIASES = Object.freeze({
  signal: ['signal', 'standardizedSignal', 'standardized_signal', 'tradingSignal', 'trading_signal'],
  position: ['position', 'positions', 'actualPosition', 'actual_position'],
  strategyReturns: ['strategyReturns', 'strategy_returns', 'returns', 'netReturns', 'net_returns'],
  benchmarkReturns: ['benchmarkReturns', 'benchmark_returns'],
  signalReturns: ['signalReturns', 'signal_returns'],
  riskFreeRate: ['riskFreeRate', 'riskFreeReturns', 'riskFreeSeries', 'risk_free', 'riskFree'],
  closePrices: ['closePrices', 'close_prices', 'close', 'price'],
  openPrices: ['openPrices', 'open_prices', 'open'],
  assetReturns: ['assetReturns', 'asset_returns'],
  cashReturns: ['cashReturns', 'cash_returns'],
  dates: ['dates', 'observationDates', 'tradeDates', 'trade_dates'],
  availableAt: ['availableAt', 'available_at', 'availability', 'availableTimes'],
  decisionTimes: ['decisionTimes', 'decisionAt', 'decision_at', 'decision_times'],
  validMask: ['validMask', 'valid_mask'],
  tradeReturns: ['tradeReturns', 'trade_returns', 'tradePnL', 'trade_pnl'],
  turnover: ['turnover', 'turnovers'],
  benchmarkIndex: ['benchmarkIndex', 'benchmark_index', 'indexLevel', 'index_level'],
  price: ['price'],
});

export const EVALUATION_FIELD_ALIASES = Object.freeze({
  A: ['A', 'annualization', 'annualizationFactor', 'annualization_factor', 'periodsPerYear', 'periods_per_year'],
  riskFree: ['riskFree', 'riskFreeRate', 'riskFreeReturns', 'risk_free'],
  winRateMode: ['winRateMode', 'win_rate_mode', 'winRate', 'win_rate'],
  requireTimestamps: ['requireTimestamps', 'require_timestamps'],
  strictAvailability: ['strictAvailability', 'strict_availability'],
  allowUnconfirmedCombos: ['_deprecated_allowUnconfirmedCombos'],
  signalInput: ['signalInput', 'signal_input'],
});

export const REGIME_FIELD_ALIASES = Object.freeze({
  type: ['type', 'id', 'regime', 'mode', 'name'],
  rate: ['rate', 'costRate', 'cost_rate'],
  buyRate: ['buyRate', 'buy_rate'],
  sellRate: ['sellRate', 'sell_rate'],
  annualRate: ['annualRate', 'annual_rate'],
  cashReturns: ['cashReturns', 'cash_returns'],
  feeRate: ['feeRate', 'fee_rate'],
  leverage: ['leverage', 'maxLeverage', 'max_leverage'],
});

function mapObjectField(obj, aliases, target) {
  if (!obj || typeof obj !== 'object') return undefined;
  if (obj[target] !== undefined) return { value: obj[target], used: target };
  for (const alias of aliases || []) {
    if (alias !== target && obj[alias] !== undefined) return { value: obj[alias], used: alias };
  }
  return undefined;
}

export function normalizeConfigFieldAliases(config) {
  if (!config || typeof config !== 'object' || Array.isArray(config)) return config;
  const out = { ...config };
  const mapping = {};
  for (const [target, aliases] of Object.entries(CONFIG_FIELD_ALIASES)) {
    const hit = mapObjectField(config, aliases, target);
    if (hit) { out[target] = hit.value; if (hit.used !== target) mapping[target] = hit.used; }
  }
  if (out.regime && typeof out.regime === 'object' && !Array.isArray(out.regime)) {
    const regime = { ...out.regime };
    for (const [target, aliases] of Object.entries(REGIME_MODULE_ALIASES)) {
      const hit = mapObjectField(out.regime, aliases, target);
      if (hit) { regime[target] = hit.value; if (hit.used !== target) mapping[`regime.${target}`] = hit.used; }
      if (regime[target] && typeof regime[target] === 'object') {
        const normalized = { ...regime[target] };
        for (const [ft, fa] of Object.entries(REGIME_FIELD_ALIASES)) {
          const fh = mapObjectField(regime[target], fa, ft);
          if (fh) { normalized[ft] = fh.value; if (fh.used !== ft) mapping[`regime.${target}.${ft}`] = fh.used; }
        }
        regime[target] = normalized;
      }
    }
    out.regime = regime;
  }
  if (out.evaluation && typeof out.evaluation === 'object' && !Array.isArray(out.evaluation)) {
    const evaluation = { ...out.evaluation };
    for (const [target, aliases] of Object.entries(EVALUATION_FIELD_ALIASES)) {
      const hit = mapObjectField(out.evaluation, aliases, target);
      if (hit) { evaluation[target] = hit.value; if (hit.used !== target) mapping[`evaluation.${target}`] = hit.used; }
    }
    out.evaluation = evaluation;
  }
  return { config: out, mapping };
}

export function normalizeDataFieldAliases(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return { data, mapping: {} };
  const out = { ...data };
  const mapping = {};
  for (const [target, aliases] of Object.entries(DATA_FIELD_ALIASES)) {
    const hit = mapObjectField(data, aliases, target);
    if (hit) {
      if (out[target] === undefined) out[target] = hit.value;
      if (hit.used !== target) mapping[target] = hit.used;
    }
  }
  // Keep explicit original key if target already existed under canonical name; provenance is recorded.
  return { data: out, mapping };
}

export const BACKTEST_CONFIG_SCHEMA = Object.freeze({
  schemaVersion: BACKTEST_SCHEMA_VERSION,
  type: 'object',
  required: ['regime', 'evaluation'],
  properties: {
    id: { type: 'string' },
    regime: {
      type: 'object', required: ['position', 'execution', 'rebalance', 'cost', 'cash', 'end'],
      modules: {
        position: ['LONG_ONLY', 'LONG_SHORT', 'CONTINUOUS'],
        execution: ['SAME_CLOSE', 'NEXT_OPEN', 'NEXT_CLOSE'],
        rebalance: ['DAILY', 'WEEKLY', 'MONTHLY'],
        cost: ['ZERO_COST', 'PROPORTIONAL', 'ASYMMETRIC'],
        cash: ['ZERO_RETURN', 'INTEREST_RETURN'],
        end: ['MARK_TO_MARKET', 'FORCE_CLOSE'],
      },
    },
    benchmark: { type: 'object|string', requiredWhenNoProvidedReturns: true, oneOf: ['BUY_AND_HOLD', 'EXTERNAL_INDEX', 'CASH', 'FIXED_WEIGHT', 'INITIAL_PORTFOLIO'] },
    evaluation: {
      type: 'object', required: ['A'],
      properties: {
        A: { type: 'number>0' }, riskFree: { type: 'number|object' },
        winRateMode: { enum: ['HOLDING_PERIOD', 'ALL_PERIOD', 'TRADE_LEVEL'] },
        requireTimestamps: { type: 'boolean' }, strictAvailability: { type: 'boolean' },
      },
    },
    metrics: { type: 'array|"all"', fixedIds: [
      'signal_sharpe', 'nonzero_ratio', 'signal_mean_duration', 'time_availability',
      'avg_holding_all', 'avg_holding_hold', 'holding_ratio', 'open_count', 'open_frequency',
      'annual_turnover', 'excess_return', 'annual_return', 'sharpe_ratio', 'benchmark_sharpe',
      'max_drawdown', 'win_rate',
    ] },
    data: { type: 'object', aliases: DATA_FIELD_ALIASES },
  },
  fixedFieldAliases: { config: CONFIG_FIELD_ALIASES, regimeModules: REGIME_MODULE_ALIASES, data: DATA_FIELD_ALIASES, evaluation: EVALUATION_FIELD_ALIASES },
});
