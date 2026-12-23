// Observation dependencies only. Numerical kernels run once, in binary64.
import { calendarLagIndices } from './dates.mjs';

export const PENDING = Symbol('awaiting observation');
const group = list => new Set(list.split(' '));
const intervals = group('delay diff diff2 pct_change roc returns yoy yoy_of_yoy cagr total_return oi_change oi_pct_change momentum mom_accel');
const adjacent = group('ts_direction_consistency ts_up_ratio ts_down_ratio rsi_sma cmo mfi hist_vol breakout_up breakout_down ts_streak ts_run_length');
const cumulative = group('obv ad_line');
const simpleSmooth = group('ema ewma ema_halflife ts_holt ts_kalman');
const compositeSmooth = group('atr rsi adx plus_di minus_di macd_line macd_signal macd_hist trix tsi keltner_mid keltner_upper keltner_lower vol_squeeze');
const panelOps = group('winsorize_cs winsorize_mad_cs');
const comparisons = group('cross_above cross_below');
const doubleWindow = group('bearish_divergence bullish_divergence corr_change');
const isPanel = value => Array.isArray(value?.[0]);
export const cellAt = (value, t, j) => !Array.isArray(value) ? value
  : Array.isArray(value[t]) ? value[t][j] : value[t];

export function latest(a, b) {
  if (a === PENDING || b === PENDING) return PENDING;
  if (a == null) return b ?? null;
  if (b == null) return a;
  return a > b ? a : b;
}

export function dependencyKind(def) {
  const { name, category } = def;
  if (name === 'ifelse' || name === 'nan_to_num') return 'active_branch';
  if (name.startsWith('cal_')) return 'calendar';
  if (name.startsWith('lead_lag_best_')) return 'bilateral';
  if (intervals.has(name)) return 'observation_offsets';
  if (category === 'cross_section' || panelOps.has(name)) return 'cross_section';
  if (simpleSmooth.has(name)) return 'resetting_state';
  if (cumulative.has(name) || compositeSmooth.has(name)) return 'causal_prefix';
  if (name === 'ts_seasonal_adjust') return 'seasonal';
  if (name === 'true_range' || comparisons.has(name)) return 'adjacent';
  if (def.windowArgs.length) return 'window';
  return 'pointwise';
}

function shapeLike(output, fn) {
  if (!Array.isArray(output)) return fn(0, 0);
  return output.map((row, t) => Array.isArray(row) ? row.map((_, j) => fn(t, j)) : fn(t, 0));
}

function widthFor(def, values) {
  const { name, windowArgs } = def;
  const widths = windowArgs.map(i => values[i]);
  if (name === 'stoch_d' || name === 'ts_vol_of_vol') return widths[0] + widths[1] - 1;
  if (name === 'ma_cross_up' || name === 'ma_cross_down') return Math.max(...widths) + 1;
  if (name === 'false_breakout_up' || name === 'false_breakout_down') return values[1] + values[2];
  if (doubleWindow.has(name)) return widths[0] * 2;
  return Math.max(...widths) + Number(adjacent.has(name));
}

function rangeMax(source, first, last, j) {
  let ready = null;
  for (let i = Math.max(0, first); i <= last; i++) ready = latest(ready, cellAt(source, i, j));
  return ready;
}

export function trackDependencies(def, args, output, ctx) {
  // slots store the value already produced by the numeric evaluator and its dependency stamp.
  const name = def?.name;
  const kind = def?.availabilityRule.kind ?? 'pointwise';
  const values = args.map(a => a.value);
  const stamps = args.map(a => a.stamp);
  const at = (a, t, j) => cellAt(stamps[a], t, j);
  const sameRow = (t, j) => stamps.reduce((stamp, source) => latest(stamp, cellAt(source, t, j)), null);

  if (kind === 'active_branch') {
    return shapeLike(output, (t, j) => {
      const a = cellAt(values[0], t, j);
      if (name === 'nan_to_num') return Number.isFinite(a) ? at(0,t,j) : latest(at(0,t,j), at(1,t,j));
      return Number.isFinite(a) ? latest(at(0,t,j), at(a ? 1 : 2,t,j)) : at(0,t,j);
    });
  }
  if (kind === 'calendar') {
    const indices = calendarLagIndices(ctx.dates, values[1]);
    return shapeLike(output, (t, j) => {
      const k = indices[t];
      const dateDeps = name === 'cal_lag' ? at(0,k,j) : latest(at(0,t,j), at(0,k,j));
      return latest(dateDeps, at(1,t,j));
    });
  }
  if (kind === 'observation_offsets') {
    const k = name === 'returns' ? 1 : values[1] ?? (name.startsWith('yoy') ? 12 : 1);
    const offsets = name === 'delay' ? [k] : ['diff2','yoy_of_yoy','mom_accel'].includes(name) ? [0,k,2*k] : [0,k];
    return shapeLike(output, (t,j) => {
      let ready = latest(at(1,t,j),at(2,t,j));
      for (const offset of offsets) ready = latest(ready, at(0,t-offset,j));
      return ready;
    });
  }
  if (kind === 'bilateral') {
    const [,,w,k] = values;
    // All contenders matter to an argmax, including an observed missing pair.
    return shapeLike(output, (t,j) => {
      const params = latest(at(2,t,j), at(3,t,j));
      const start = t-w+1;
      if (start < k) return params;
      if (t+k >= ctx.T) return PENDING;
      const endOfSearch = latest(ctx.dateStamps[t+k],rangeMax(stamps[1],start-k,t+k,j));
      return latest(params, latest(rangeMax(stamps[0],start,t,j), endOfSearch));
    });
  }
  if (kind === 'cross_section') {
    const rowStamps = Array.from({length:ctx.T}, (_,t) => stamps.reduce((last, source) => {
      if (isPanel(source)) return source[t].reduce(latest,last);
      return latest(last,cellAt(source,t,0));
    },null));
    return shapeLike(output, t => rowStamps[t]);
  }
  if (kind === 'resetting_state' || kind === 'causal_prefix') {
    const prefix = [];
    return shapeLike(output, (t,j) => {
      const current = name === 'keltner_mid' ? latest(at(2,t,j), latest(at(3,t,j),at(4,t,j))) : sameRow(t,j);
      // A known missing input starts a new run. A still-pending input cannot reset state.
      if (kind === 'resetting_state' && !Number.isFinite(cellAt(values[0],t,j)) && at(0,t,j) !== PENDING) {
        prefix[j] = current;
      } else {
        prefix[j] = latest(prefix[j],current);
      }
      return prefix[j];
    });
  }
  if (kind === 'seasonal') {
    const period = values[1];
    const seen = new Map();
    return shapeLike(output, (t,j) => {
      const key = (t % period) * (ctx.N ?? 1) + j;
      const d = latest(seen.get(key), sameRow(t,j));
      seen.set(key,d);
      return d;
    });
  }
  if (kind === 'adjacent') {
    return shapeLike(output, (t,j) => name === 'true_range'
      ? latest(latest(at(0,t,j),at(1,t,j)),at(2,t-1,j))
      : latest(sameRow(t,j),t ? sameRow(t-1,j) : null));
  }
  if (kind === 'window') {
    if (name === 'ts_autocorr') {
      const [,w,k] = values;
      return shapeLike(output, (t,j) => latest(latest(at(1,t,j),at(2,t,j)),
        latest(rangeMax(stamps[0],t-w+1,t-k,j),rangeMax(stamps[0],t-w+k+1,t,j))));
    }
    const width = widthFor(def,values);
    return shapeLike(output, (t,j) => stamps.reduce((stamp,source) =>
      latest(stamp,rangeMax(source,t-width+1,t,j)),null));
  }
  return shapeLike(output,sameRow);
}
