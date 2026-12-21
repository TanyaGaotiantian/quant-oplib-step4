// Causality audit: output at t must not change when any input after t is perturbed.
import assert from 'node:assert/strict';
import { evaluateFormula } from '../src/index.mjs';

const T = 420;
function series(seed, base = 100) {
  let s = seed;
  const out = [];
  for (let i = 0; i < T; i++) { s = (s * 1664525 + 1013904223) >>> 0; const u = (s / 4294967296); out.push(base + 10 * Math.sin(i / 9) + 3 * (u - 0.5) + i * 0.02); }
  return out;
}
const close = series(1); const open = close.map((v, i) => v + (i % 7 - 3) * 0.05);
const high = close.map((v, i) => v + 0.5 + (i % 5) * 0.1); const low = close.map((v, i) => v - 0.45);
const volume = close.map((v, i) => 1000 + ((i * 37) % 500)); const oi = close.map((v, i) => 3000 + ((i * 53) % 800));
const x = close.map((v, i) => v - 100); const y = open.map((v, i) => v - 100); const cond = x.map(v => (v > 0 ? 1 : 0));
const dates = Array.from({ length: T }, (_, i) => { const d = new Date(Date.UTC(2020, 0, 1 + i)); return d.toISOString().slice(0, 10); });
const baseData = { open, high, low, close, volume, oi, x, y, cond };
const CUT = 300;

const formulas = [
  'sma(close,20)', 'ema(close,20)', 'wma(close,20)', 'ema_halflife(close,10)', 'diff(close,1)', 'pct_change(close,20)',
  'cal_pct_change(x,12)', 'diff2(close,1)', 'ts_slope(close,20)', 'ts_r2(close,20)', 'ts_trend(close,20)', 'ts_cycle(close,20)',
  'ts_streak(close,20)', 'ts_direction_consistency(close,20)', 'ts_up_ratio(close,20)', 'ts_autocorr(close,20,1)',
  'ts_std(close,20)', 'ts_variance(close,20)', 'ts_median(close,20)', 'ts_min(close,20)', 'ts_max(close,20)',
  'ts_quantile(close,20,0.3)', 'ts_rank(close,20)', 'ts_zscore(close,20)', 'ts_robust_z(close,20)',
  'ts_drawdown(close,20)', 'ts_max_drawdown(close,20)', 'ts_range_position(close,20)', 'ts_dist_high_pct(close,20)',
  'ts_time_since_high(close,20)', 'ts_skew(close,20)', 'ts_kurt(close,20)', 'ts_cvar(close,20,0.1)', 'ts_hist_var(close,20,0.1)',
  'ts_tail_contrib(close,20,0.1)', 'ts_jump_fraction(close,20,2)', 'ts_upside_std(close,20)', 'ts_downside_std(close,20)',
  'ts_cv(close,20)', 'ts_vol_of_vol(close,10,20)', 'ts_hp_trend(close,20,100)', 'ts_hp_cycle(close,20,100)',
  'ts_seasonal_adjust(close,10)', 'ts_kalman(close,0.1,1)', 'ts_holt(close,0.2,0.05)',
  'rolling_corr(x,y,20)', 'rolling_cov(x,y,20)', 'rolling_beta(y,x,20)', 'rolling_alpha(y,x,20)', 'rolling_resid(y,x,20)',
  'rolling_rank_corr(x,y,20)', 'corr_change(x,y,20)', 'conditional_corr(x,y,cond,20)', 'lead_lag_best_lag(x,y,20,5)',
  'lead_lag_best_corr(x,y,20,5)', 'ts_mean_if(x,cond,20)', 'ts_sum_if(x,cond,20)', 'ts_count_if(cond,20)', 'ts_bin(close,20,4)',
  'ts_minmax(close,20)', 'ts_demean(close,20)', 'winsorize_ts(close,0.1,0.9,20)', 'winsorize_mad_ts(close,3,20)',
  'ts_normal_score(close,20)', 'orthogonality_resid(y,x,20)', 'pca_score(20,x,y)', 'mean_z(20,x,y)',
  'weighted_sum(x,0.5,y,0.5)', 'mean_multi(x,y,close)', 'sum_multi(x,y,close)',
  'true_range(high,low,close)', 'atr(high,low,close,14)', 'atr_sma(high,low,close,14)', 'rsi(close,14)', 'rsi_sma(close,14)',
  'cmo(close,14)', 'stoch_k(high,low,close,14)', 'stoch_d(high,low,close,14,5)', 'williams_r(high,low,close,14)',
  'cci(high,low,close,14)', 'hist_vol(close,20,252)', 'parkinson_vol(high,low,20,252)', 'garman_klass_vol(open,high,low,close,20,252)',
  'boll_mid(close,20)', 'boll_std(close,20)', 'boll_upper(close,20,2)', 'boll_lower(close,20,2)', 'boll_bandwidth(close,20,2)',
  'boll_percent_b(close,20,2)', 'keltner_mid(high,low,close,20,14)', 'keltner_upper(high,low,close,20,14,2)', 'keltner_lower(high,low,close,20,14,2)',
  'vol_squeeze(high,low,close,20,2)', 'obv(close,volume)', 'ad_line(high,low,close,volume)', 'cmf(high,low,close,volume,20)',
  'mfi(high,low,close,volume,14)', 'vwap_rolling(high,low,close,volume,20)', 'volume_oscillator(volume,5,20)',
  'price_volume_corr(close,volume,20)', 'price_oi_corr(close,oi,20)', 'macd_line(close,10,20)', 'macd_signal(close,10,20,5)',
  'macd_hist(close,10,20,5)', 'ma_cross_up(close,5,20)', 'ma_cross_down(close,5,20)', 'ma_bull_stack(close,5,10,20)',
  'trix(close,10)', 'tsi(close,10,5)', 'momentum(close,20)', 'mom_accel(close,20)', 'donchian_high(high,20)', 'donchian_low(low,20)',
  'donchian_mid(high,low,20)', 'donchian_position(high,low,close,20)', 'breakout_up(close,20)', 'breakout_down(close,20)',
  'false_breakout_up(close,20,5)', 'false_breakout_down(close,20,5)', 'bearish_divergence(close,momentum(close,20),20)',
  'bullish_divergence(close,momentum(close,20),20)', 'adx(high,low,close,14)', 'plus_di(high,low,close,14)', 'minus_di(high,low,close,14)',
  'aroon_up(high,14)', 'aroon_down(low,14)', 'ts_win_rate(pct_change(close,1),20)',
];

let failed = 0;
for (const f of formulas) {
  const a = evaluateFormula(f, baseData, { dates });
  const data2 = {};
  for (const [k, v] of Object.entries(baseData)) {
    data2[k] = Array.isArray(v) ? v.map((val, i) => (i > CUT ? val * 1.7 + 13 * Math.sin(i) : val)) : v;
  }
  const b = evaluateFormula(f, data2, { dates });
  let bad = false;
  // Signed lead-lag results anchored at t are available only after t + maxLag.
  const horizon = /^lead_lag_best_/.test(f) ? Number(f.match(/,(\d+)\)$/)[1]) : 0;
  for (let i = 0; i <= CUT - horizon; i++) {
    const va = a.values[i], vb = b.values[i];
    if (Number.isNaN(va) !== Number.isNaN(vb) || (!Number.isNaN(va) && Math.abs(va - vb) > 1e-9 * Math.max(1, Math.abs(va)))) { bad = true; console.error('CAUSALITY FAIL', f, 't=', i, va, vb); break; }
  }
  if (bad) failed++;
}
console.log(`causality audit: formulas=${formulas.length} failed=${failed}`);
process.exit(failed ? 1 : 0);
