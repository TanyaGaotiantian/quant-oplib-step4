// Frozen minimal operator basis and control-layer dispatch.
// Pointwise primitives: + - * / exp ln log1p pow round if < sin cos floor isnan
// Memory/control primitives: lag cal_lag row_index roll_sum roll_var roll_quantile
//   roll_rank roll_cov rec_ema window_apply state_apply panel_apply linear_apply special_apply
export const POINTWISE_PRIMITIVES = [
  '+', '-', '*', '/', 'exp', 'ln', 'log1p', 'pow', 'round', 'if', '<', 'sin', 'cos', 'floor', 'isnan',
];
export const MEMORY_PRIMITIVES = [
  'lag', 'cal_lag', 'row_index', 'roll_sum', 'roll_var', 'roll_quantile', 'roll_rank', 'roll_cov',
  'rec_ema', 'window_apply', 'state_apply', 'panel_apply', 'linear_apply', 'special_apply',
];
export const PRIMITIVE_OPS = [...POINTWISE_PRIMITIVES, ...MEMORY_PRIMITIVES];
export const PRIMITIVE_SET = new Set(PRIMITIVE_OPS);
export const CONTROL_APPLY_OPS = new Set(['window_apply', 'state_apply', 'panel_apply', 'linear_apply', 'special_apply']);
// Control rules (mode names) are explicit allow-lists; high-level financial operators are no
// longer emitted as tree nodes. Each rule maps to the verified library implementation.
export const CONTROL_RULES = {
  state_apply: new Set(['ema','ema_halflife','wma','rsi','rsi_sma','macd_line','macd_signal','macd_hist','adx','plus_di','minus_di','trix','tsi','atr','atr_sma','ts_kalman','ts_holt','ts_hp_trend','ts_hp_cycle','vol_squeeze']),
  linear_apply: new Set(['ts_slope','ts_slope_pct','ts_r2','ts_trend','ts_cycle','ts_residual','rolling_beta','rolling_alpha','rolling_resid','rolling_rank_corr','orthogonality_resid','pca_score','cs_resid','cs_resid2','cs_rank_corr']),
  special_apply: new Set(['norm_ppf','norm_cdf','probit','normal_score','lead_lag_best_lag','lead_lag_best_corr']),
  panel_apply: new Set(['signed_log','box_cox','yeo_johnson','zscore_fixed','bin_equal_width','cross_above','cross_below','ts_minmax','ts_demean','winsorize_ts','winsorize_cs','winsorize_mad_ts','winsorize_mad_cs','ts_normal_score','weighted_sum','mean_multi','sum_multi','mean_z']),
};
