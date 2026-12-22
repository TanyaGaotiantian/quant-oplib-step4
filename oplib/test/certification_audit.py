"""Run the certification coverage audit and emit an evidence JSON record."""

import argparse
import json
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from quant_oplib import (
    CertificationPolicy,
    certification_catalog,
    certified_evaluate_many,
)

# One end-to-end sample per wired rule, with explicit arguments for the
# exceptional signatures. Policy deliberately disables extra stress and primitive tracing here.
POINT_EXPRESSIONS = """
abs(x) sign(x) floor(x) ceil(x) round(x,2) exp(p) log(x) log10(x) log2(x) log1p(p)
sqrt(x) tanh(p) sinh(p) cosh(p) sigmoid(p) relu(x) clip(x,100,110) pow(p,2)
min(x,y) max(x,y) div(x,y) safe_div(x,y) gt(x,y) ge(x,y) lt(x,y) le(x,y)
eq(x,y) ne(x,y) ifelse(x<110,x,y) and(x,y) or(x,y) not(x) isnan(x) isfinite(x)
nan_to_num(x,0) threshold(x,110) zscore_fixed(x,110,3)
weighted_sum(x,0.25,y,0.75) mean_multi(x,y,h) sum_multi(x,y,h)
norm_cdf(p) normal_score(p) probit(p) cbrt(x) softplus(p) sign_amplitude(p,0.5)
signed_log(x) box_cox(x,0.3) yeo_johnson(x,0.3) bin_equal_width(x,100,130,7)
"""

TIME_EXPRESSIONS = """
delay(x,1) diff(x,1) diff2(x,1) pct_change(x,1) returns(x) roc(x,1) yoy(x,2) yoy_of_yoy(x,2)
total_return(x,2) sma(x,4) ts_mean(x,4) ts_sum(x,4) ts_std(x,4) ts_variance(x,4) ts_median(x,4)
ts_min(x,4) ts_max(x,4) ts_range(x,4) ts_quantile(x,4,0.25) ts_rank(x,4) ts_percentile(x,4)
ts_zscore(x,4) ts_deviation(x,4) ts_deviation_pct(x,4) ts_range_position(x,4)
ts_dist_high_pct(x,4) ts_dist_low_pct(x,4) ts_time_since_high(x,4) ts_time_since_low(x,4)
ema(x,4) ewma(x,0.2) ts_streak(x,4) ts_run_length(x,4) ts_direction_consistency(x,4)
ts_up_ratio(x,4) ts_down_ratio(x,4) ts_win_rate(x,4) rolling_corr(x,y,4)
rolling_rank_corr(x,y,4) lead_lag_best_lag(x,y,4,1) lead_lag_best_corr(x,y,4,1)
ts_hp_trend(x,4,7) ts_hp_cycle(x,4,7) ts_seasonal_adjust(x,3) ts_kalman(x,0.1,1)
ts_holt(x,0.2,0.3) ts_skew(x,4) ts_kurt(x,4) ts_jump_fraction(x,4,1)
ts_cv(x,4) ts_demean(x,4) ts_normal_score(x,4) pca_score(5,x,y) cagr(x,4) ts_mad(x,4)
ts_mean_abs_dev(x,4) ts_robust_z(x,4) ts_drawdown(x,4) ts_max_drawdown(x,4) ts_slope(x,4)
ts_r2(x,4) ts_slope_pct(x,4) ts_trend(x,4) ts_cycle(x,4) ts_residual(x,4) ema_halflife(x,3) wma(x,4)
ma_diff(x,2,4) ma_ratio(x,2,4) ts_highpass(x,4) ts_lowpass(x,4) ts_autocorr(x,4,1)
rolling_cov(x,y,4) rolling_beta(x,y,4) rolling_alpha(x,y,4) rolling_resid(x,y,4) corr_change(x,y,4)
conditional_corr(x,y,gt(x,100),4) ts_cvar(x,4,0.3) ts_hist_var(x,4,0.3) ts_tail_contrib(x,4,0.3)
ts_upside_std(x,4) ts_downside_std(x,4) ts_vol_of_vol(x,4,3) ts_mean_if(x,gt(x,103),4)
ts_sum_if(x,gt(x,103),4) ts_count_if(gt(x,103),4) ts_bin(x,4,3) ts_var(x,4,0.3)
cross_above(x,y) cross_below(x,y) ts_minmax(x,4) winsorize_ts(x,0.1,0.9,4) winsorize_mad_ts(x,2,4)
orthogonality_resid(x,y,4) mean_z(4,x,y)
"""

TECH_EXPRESSIONS = """
true_range(h,l,x) atr(h,l,x,4) atr_sma(h,l,x,4) rsi(x,4) rsi_sma(x,4) cmo(x,4)
stoch_k(h,l,x,4) stoch_d(h,l,x,4,2) williams_r(h,l,x,4) cci(h,l,x,4)
keltner_mid(h,l,x,3,4) keltner_upper(h,l,x,3,4,2) keltner_lower(h,l,x,3,4,2)
obv(x,v) ad_line(h,l,x,v) cmf(h,l,x,v,4) mfi(h,l,x,v,4) vwap_rolling(h,l,x,v,4)
price_volume_corr(x,v,4) price_oi_corr(x,y,4) macd_line(x,2,4) macd_signal(x,2,4,2)
macd_hist(x,2,4,2) ma_cross_up(x,2,4) ma_cross_down(x,2,4) ma_bull_stack(x,2,3,4)
trix(x,3) tsi(x,3,2) breakout_up(x,4) breakout_down(x,4) false_breakout_up(x,4,3)
false_breakout_down(x,4,3) bearish_divergence(x,y,4) bullish_divergence(x,y,4) adx(h,l,x,4)
plus_di(h,l,x,4) minus_di(h,l,x,4) aroon_up(h,4) aroon_down(l,4) hist_vol(x,4,252)
parkinson_vol(h,l,4,252) garman_klass_vol(o,h,l,x,4,252) vol_squeeze(h,l,x,4,2)
boll_mid(x,4) boll_std(x,4) boll_upper(x,4,2) boll_lower(x,4,2) boll_bandwidth(x,4,2)
boll_percent_b(x,4,2) volume_oscillator(v,2,4) oi_change(v,1) oi_pct_change(v,1)
momentum(x,3) mom_accel(x,3) donchian_high(h,4) donchian_low(l,4) donchian_mid(h,l,4) donchian_position(h,l,x,4)
"""

PANEL_EXPRESSIONS = """
cs_rank(x) cs_rank_corr(x,y) cs_resid2(x,y,z) cs_mean(x) cs_sum(x) cs_min(x)
cs_max(x) cs_std(x) cs_demean(x) cs_zscore(x) cs_median(x) cs_range(x) cs_quantile(x,0.4)
cs_pct(x) cs_dispersion(x) cs_iqr(x) cs_high_low_spread(x,0.2) cs_concentration(x) cs_breadth(x)
cs_top_contribution(x,0.4) cs_tail_contribution(x,0.4) cs_group_demean(x,g) cs_group_zscore(x,g)
cs_industry_neutral(x,g) cs_resid(x,y) winsorize_cs(x,0.1,0.9) winsorize_mad_cs(x,2)
"""

CALENDAR_EXPRESSIONS = "cal_lag(x,1) cal_diff(x,1) cal_pct_change(x,1) cal_yoy(x,12)"

BOUNDARIES = {
    "safe_div": "formal_boundary_error_categories",
    "div": "formal_boundary_error_categories",
    "log": "formal_boundary_error_categories",
    "sqrt": "formal_boundary_error_categories",
    "exp": "formal_boundary_error_categories",
    "sma": "formal_boundary_error_categories",
    "threshold": "input_uncertainty_and_hypothetical_stress_are_distinct",
    "normal_score": "normal_precision_escalation_and_pca",
    "pca_score": "normal_precision_escalation_and_pca",
    "cs_resid2": "panel_regression_and_near_singular_boundary",
    "lead_lag_best_lag": "dynamic_availability_and_signed_lead_lag",
    "lead_lag_best_corr": "dynamic_availability_and_signed_lead_lag",
    "atr": "precision_cases.test_atr_reseeds_with_two_consecutive_true_ranges",
    "round": "precision_cases.test_interval_composition_and_discrete_controls",
    "ts_hp_trend": "precision_cases.test_hp_filter_matrix_residual_enclosure",
    "ts_hp_cycle": "precision_cases.test_hp_filter_matrix_residual_enclosure",
    "cal_pct_change": "precision_cases.test_calendar_month_end_and_future_lag_guard",
    "cal_lag": "row_windows_and_calendar_month_end",
    "delay": "row_windows_and_calendar_month_end",
    "rolling_cov": "row_windows_and_calendar_month_end",
    "ts_sum": "precision_cases.test_compensated_rolling_sum_and_warmup",
    "cs_rank_corr": "precision_cases.test_average_rank_and_cross_sectional_missing_mask",
    "ts_rank": "precision_cases.test_rank_ties_and_quantile_interpolation",
    "ts_quantile": "precision_cases.test_rank_ties_and_quantile_interpolation",
    "ts_zscore": "precision_cases.test_nearly_constant_zscore_exposes_rounded_mean",
    "ema": "recursive_reseeding_status_and_availability",
    "ewma": "recursive_reseeding_status_and_availability",
    "rsi": "recursive_reseeding_status_and_availability",
    "ts_holt": "recursive_reseeding_status_and_availability",
    "ts_kalman": "recursive_reseeding_status_and_availability",
    "conditional_corr": "formal_no_selected_pairs_never_publish",
}


def count_rows(output):
    return Counter(
        row["status"]
        for xs in output["rows"]
        for row in (xs if isinstance(xs, list) else [xs])
    )


def exercise(exprs, data, axis, available=None):
    names = list(data)
    for i in range(0, len(exprs), 12):
        batch = exprs[i : i + 12]
        options = {
            "dates": axis,
            "available_at": available or {k: axis for k in names},
            "policy": CertificationPolicy(
                stress_rtol="0", max_work=800_000, max_primitive_trace=0
            ),
        }
        for expr, r in zip(
            batch, certified_evaluate_many(batch, data, **options), strict=True
        ):
            yield (
                expr.split("(")[0],
                {
                    "expression": expr,
                    "state": r["status"],
                    "certified": r["certified"],
                    "cells": dict(count_rows(r)),
                    "reason": r.get("reason"),
                },
            )


def run_audit():
    x = [101, 104, 102, 109, 112, 106, 114, 115, 111, 116, 110, 108, 118, 120, 117, 124]
    y = [99, 110, 115, 102, 107, 109, 108, 113, 105, 112, 118, 115, 117, 120, 113, 117]
    data = {
        "x": x,
        "y": y,
        "h": [n + 2 + (i % 3) for i, n in enumerate(x)],
        "l": [n - 2 - (i % 2) for i, n in enumerate(x)],
        "o": [n + i % 3 - 1 for i, n in enumerate(x)],
        "v": [300 + (i * 73) % 400 for i in range(len(x))],
        "p": ["0.2", "0.4", "0.6", "0.8"] * 4,
    }
    axis = [(date(2025, 1, 1) + timedelta(i)).isoformat() for i in range(len(x))]
    evidence = dict(
        exercise(
            (POINT_EXPRESSIONS + TIME_EXPRESSIONS + TECH_EXPRESSIONS).split(),
            data,
            axis,
        )
    )
    months = [f"{2024 + i // 12}-{i % 12 + 1:02d}-28" for i in range(len(x))]
    evidence.update(exercise(CALENDAR_EXPRESSIONS.split(), {"x": x}, months))
    panel = {
        "x": [[3, 2, 7, 5, 8]],
        "y": [[1, 4, 2, 5, 3]],
        "z": [[3, 1, 6, 5, 2]],
        "g": [[1, 1, 2, 2, 2]],
    }
    evidence.update(
        exercise(
            PANEL_EXPRESSIONS.split(),
            panel,
            [axis[0]],
            {k: [[axis[0]] * 5] for k in panel},
        )
    )
    entries = []
    for item in certification_catalog():
        name = item["name"]
        check = evidence.get(name)
        entries.append(
            {
                "name": name,
                "category": item["category"],
                "reference": item["independent_reference"],
                "interval_propagation": item["interval_propagation"],
                "control": item["expansion"],
                "boundary_test": BOUNDARIES.get(name),
                "end_to_end_sample": check,
                "pending_reason": item["reason"]
                or (
                    "Formal fixture missing"
                    if check is None
                    else None
                    if check["certified"]
                    else check["reason"] or check["state"]
                ),
            }
        )
    return {
        "registered": len(entries),
        "reference": sum(r["reference"] for r in entries),
        "interval_propagation": sum(r["interval_propagation"] for r in entries),
        "boundary_test": sum(r["boundary_test"] is not None for r in entries),
        "end_to_end_exercised": sum(
            r["end_to_end_sample"] is not None for r in entries
        ),
        "end_to_end_passed": sum(
            r["end_to_end_sample"] is not None and r["end_to_end_sample"]["certified"]
            for r in entries
        ),
        "operators": entries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_audit()
    summary = {k: v for k, v in report.items() if k != "operators"}
    if args.output:
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary))
    for record in report["operators"]:
        if record["end_to_end_sample"] and not record["end_to_end_sample"]["certified"]:
            print(record["name"], record["end_to_end_sample"])
