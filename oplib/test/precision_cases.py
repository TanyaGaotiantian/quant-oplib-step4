#!/usr/bin/env python3
"""Precision regression cases with independent references for fixed inputs."""

import math
import sys
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from quant_oplib import evaluate_many
from offline.precision_controls import (
    Interval, PrecisionUnverified, average_ranks, bisect_increasing, calendar_lag_indices,
    error_check, lagged_pairs, linear_solution_bounds, orient_principal_loading,
    round_integer, seeded_average, strict_less, trailing_window,
)


def threshold_check(candidate, reference, boundary):
    if reference.lower > boundary:
        expected = 1
    elif reference.upper <= boundary:
        expected = 0
    else:
        return "THRESHOLD_UNCERTAIN"
    return "PASS" if candidate == expected else "THRESHOLD_FLIP"


def divide_reference(numerator, denominator):
    try:
        return "DEFINED", Interval.exact(numerator) / denominator
    except ZeroDivisionError:
        return "DOMAIN_ERROR", None
    except PrecisionUnverified:
        return "DOMAIN_UNCERTAIN", None


class PrecisionCases(unittest.TestCase):
    def candidates(self, formulas, columns, **options):
        results = evaluate_many(formulas, columns, **options)
        for expr, result in zip(formulas, results, strict=True):
            self.assertTrue(result["ok"], f"{expr}: {result.get('error')}")
        return [result["values"] for result in results]

    def require_check(self, candidate, reference, expected="PASS", **tolerances):
        status, error_min, error_max = error_check(candidate, reference, **tolerances)
        if status != expected:
            error = "undefined" if error_max is None else f"[{float(error_min):.3e}, {float(error_max):.3e}]"
            self.fail(f"candidate={candidate!r}, error range={error}, expected {expected}, got {status}")
        return error_max

    def test_interval_decision_and_zero_error_budget(self):
        ref = Interval(Fraction(1), Fraction(2))
        # The nearest and farthest distances are 0 and 1/2 respectively.
        self.assertEqual(
            error_check(1.5, ref, atol=Fraction("0.5"), rtol=0),
            ("PASS", 0, Fraction("0.5")),
        )
        self.require_check(1.5, ref, "UNVERIFIED", atol=Fraction("0.49"), rtol=0)
        self.require_check(3, ref, "PRECISION_FAIL", atol=Fraction("0.99"), rtol=0)
        self.require_check(0, Interval.exact(0), atol=0, rtol=0)
        # The upper endpoint's larger tolerance cannot establish a pass.
        self.require_check(1, ref, "UNVERIFIED", atol=0, rtol=Fraction("0.75"))

    def test_binary64_representation_of_decimal_addition(self):
        (values,) = self.candidates(["0.1 + 0.2"], {"row": [0]})
        error = self.require_check(values[0], Interval.exact("0.3"))
        self.assertGreater(error, 0)

    def test_input_rounding_is_visible_in_a_small_spread(self):
        (spread,) = self.candidates(["a - b"], {"a": ["10000000000000001"], "b": ["10000000000000000"]})
        self.require_check(spread[0], Interval.exact(1), "PRECISION_FAIL")

    def test_cancellation_and_threshold_flip(self):
        expr = "(x + 1) - x"
        intermediate, root, signal = self.candidates(
            ["x + 1", expr, f"threshold({expr}, 0.5)"], {"x": ["10000000000000000"]},
        )
        self.assertEqual(self.require_check(intermediate[0], Interval.exact(10**16 + 1)), 1)
        self.assertEqual(self.require_check(root[0], Interval.exact(1), "PRECISION_FAIL"), 1)
        self.assertEqual(threshold_check(signal[0], Interval.exact(1), Fraction("0.5")), "THRESHOLD_FLIP")

    def test_log1p_preserves_tiny_changes(self):
        columns = {"x": ["1e-16"]}
        (naive,) = self.candidates(["log(1 + x)"], columns, rewrite_stable=False)
        rewritten, stable = self.candidates(["log(1 + x)", "log1p(x)"], columns)
        reference = Interval.exact("1.0000000000000001").ln()
        # The default absolute tolerance is much larger than this entire signal.
        self.require_check(naive[0], reference, "PRECISION_FAIL", atol=Fraction("1e-30"))
        self.require_check(rewritten[0], reference, atol=Fraction("1e-30"))
        self.require_check(stable[0], reference, atol=Fraction("1e-30"))

    def test_near_zero_and_signed_zero_division(self):
        (quotient,) = self.candidates(["1 / x"], {"x": ["0", "-0", "1e-300", "-1e-300", "5e-324"]})
        self.assertEqual(quotient[:2], [None, None])
        self.assertEqual(divide_reference(1, Interval.exact(0))[0], "DOMAIN_ERROR")
        self.assertEqual(
            divide_reference(1, Interval(Fraction("-1e-18"), Fraction("1e-18")))[0], "DOMAIN_UNCERTAIN",
        )
        for candidate, x in zip(quotient[2:4], ["1e-300", "-1e-300"], strict=True):
            status, reference = divide_reference(1, Interval.exact(x))
            self.assertEqual(status, "DEFINED")
            self.require_check(candidate, reference)
        self.require_check(quotient[4], Interval.exact(1 / Fraction("5e-324")), "PRECISION_FAIL")

    def test_domain_boundaries_for_log_sqrt_and_pow(self):
        log, sqrt, pow_ = self.candidates(
            ["log(x)", "sqrt(x)", "x ^ 0.5"], {"x": ["-1e-300", "0", "1e-300"]},
        )
        self.assertEqual(log[:2], [None, None])
        self.assertEqual(sqrt[:2], [None, 0])
        self.assertEqual(pow_[:2], [None, 0])
        self.require_check(log[2], Interval.exact("1e-300").ln(), atol=0)
        for result in (sqrt, pow_):
            self.require_check(result[2], Interval.exact("1e-150"), atol=0)

    def test_exponential_overflow_and_underflow(self):
        (values,) = self.candidates(["exp(x)"], {"x": ["710", "-750", "0"]})
        self.require_check(values[0], Interval.exact(710).exp(), "PRECISION_FAIL")
        ref = Interval.exact(-750).exp()
        self.require_check(values[1], ref)
        self.require_check(values[1], ref, "PRECISION_FAIL", atol=0)
        self.require_check(values[2], Interval.exact(1), atol=0, rtol=0)

    def test_compensated_rolling_sum_and_warmup(self):
        raw = ["1e16", "1", "-1e16", None, "1", "2", "3"]
        total, unchanged = self.candidates(["ts_sum(x, 3)", "ts_sum(x, 1)"], {"x": raw})
        for i, value in enumerate(total):
            window = raw[max(0, i - 2):i + 1]
            if len(window) < 3 or None in window:
                self.assertIsNone(value, f"row {i}")
            else:
                self.require_check(value, Interval.exact(sum(map(Fraction, window))), atol=0, rtol=0)
        self.assertEqual(unchanged, [None if x is None else float(x) for x in raw])

    def test_sample_std_and_constant_zscore(self):
        std, population = self.candidates(
            ["ts_std(x, 3)", "ts_variance(x, 3, 0)"], {"x": ["100000001", "100000002", "100000003"]},
        )
        self.assertEqual(std[:2], [None, None])
        self.require_check(std[2], Interval.exact(1), atol=0, rtol=0)
        self.require_check(population[2], Interval.exact(Fraction(2, 3)))
        (constant,) = self.candidates(["ts_zscore(x, 2)"], {"x": ["10", "10"]})
        self.assertEqual(constant, [None, None])

    def test_nearly_constant_zscore_centers_before_rounding_absolute_mean(self):
        (result,) = self.candidates(["ts_zscore(x, 2)"], {"x": ["10000000000000000", "10000000000000002"]})
        # Centered samples are -1 and 1, giving sample variance 2.
        ref = Interval.exact("0.5").sqrt()
        self.assertIsNone(result[0])
        naive_mean = (1e16 + (1e16 + 2)) / 2
        self.require_check(((1e16 + 2) - naive_mean) / 2, ref, "PRECISION_FAIL")
        self.require_check(result[1], ref)

    def test_rank_ties_and_quantile_interpolation(self):
        rank, quantile, signal = self.candidates(
            ["ts_rank(x, 2)", "ts_quantile(x, 2, 0.25)", "threshold(ts_rank(x, 2), 0.6)"],
            {"x": ["1", "1", "1.000000000000000001"]},
        )
        self.assertEqual((rank[0], quantile[0], signal[0]), (None, None, None))
        self.require_check(rank[1], Interval.exact("0.5"), atol=0, rtol=0)
        self.require_check(rank[2], Interval.exact("0.75"), "PRECISION_FAIL", atol=0, rtol=0)
        self.require_check(quantile[2], Interval.exact("1.00000000000000000025"))
        self.assertEqual(threshold_check(signal[2], Interval.exact("0.75"), Fraction("0.6")), "THRESHOLD_FLIP")

    def test_strict_threshold_and_uncertain_input_interval(self):
        below, above = math.nextafter(1, 0), math.nextafter(1, math.inf)
        (signal,) = self.candidates(["threshold(x, 1)"], {"x": [below, 1, above]})
        for x, actual in zip((below, 1, above), signal, strict=True):
            self.assertEqual(threshold_check(actual, Interval.exact(x), 1), "PASS")
        self.assertEqual(threshold_check(0, Interval(Fraction(below), Fraction(above)), 1), "THRESHOLD_UNCERTAIN")
        self.assertEqual(threshold_check(0, Interval(Fraction(below), Fraction(1)), 1), "PASS")

    def test_long_ema_exact_reference_and_future_perturbation(self):
        length, window = 4096, 20
        raw = [str(Decimal(100_000 + (i * 17) % 39).scaleb(-3)) for i in range(length)]
        (ema,) = self.candidates(["ema(x, 20)"], {"x": raw})
        self.assertEqual(ema[:window - 1], [None] * (window - 1))
        alpha = Fraction(2, window + 1)
        reference = sum(map(Fraction, raw[:window])) / window
        peak_error = self.require_check(ema[window - 1], Interval.exact(reference))
        for i in range(window, length):
            reference += alpha * (Fraction(raw[i]) - reference)
            root_error = self.require_check(ema[i], Interval.exact(reference))
            peak_error = max(peak_error, root_error)
        print(f"EMA ({length} rows): peak absolute error={float(peak_error):.3e}, final={float(root_error):.3e}")

        split = length // 2
        (perturbed,) = self.candidates(["ema(x, 20)"], {"x": raw[:split] + [None] + ["1e6"] * (length - split - 1)})
        self.assertEqual(perturbed[:split], ema[:split])
        self.assertEqual(perturbed[split:split + window], [None] * window)
        for value in perturbed[split + window:]:
            self.require_check(value, Interval.exact(1_000_000))

    def test_correlation_on_mixed_scales(self):
        (corr,) = self.candidates(
            ["rolling_corr(a, b, 3)"], {"a": ["-1e100", "0", "1e100"], "b": ["-1e-100", "0", "1e-100"]},
        )
        self.assertEqual(corr[:2], [None, None])
        self.require_check(corr[2], Interval.exact(1))

    def test_ill_conditioned_regression_detected_against_svd(self):
        x = [-2, -1, 1, 2, 3]
        perturbation = [1, -1, 1, -1, 1]
        x2 = [str(Decimal(a) + Decimal(b).scaleb(-10)) for a, b in zip(x, perturbation, strict=True)]
        y = np.array([1 + v for v in perturbation])
        condition = np.linalg.cond(np.column_stack((np.ones(len(x)), x, list(map(float, x2)))))
        self.assertGreater(condition, 1e10)
        # Subtract and rescale the second regressor in decimal arithmetic
        # before SVD. The design retains the same column space.
        independent = [(Fraction(b) - a) * 10**10 for a, b in zip(x, x2, strict=True)]
        design = np.column_stack((np.ones(len(x)), x, list(map(float, independent))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        self.assertEqual(rank, 3)
        np.testing.assert_allclose(y - design @ coefficients, 0, atol=1e-13, rtol=0)
        (residual,) = self.candidates(["cs_resid2(y, a, b)"], {"y": [y.tolist()], "a": [x], "b": [x2]})
        # The analytical residual is zero since y = 1 + (x2 - x) * 10**10.
        self.assertTrue(any(error_check(value, Interval.exact(0))[0] == "PRECISION_FAIL" for value in residual[0]))

    def test_xlsx_readback_can_flip_a_threshold_within_numeric_budget(self):
        value = math.nextafter(1, math.inf)
        (candidate,) = self.candidates(["x"], {"x": [value]})
        workbook = Workbook()
        workbook.active["A1"] = candidate[0]
        workbook.active["A1"].number_format = "0.0000000000000000"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "precision.xlsx"
            workbook.save(path)
            reloaded = load_workbook(path, read_only=True, data_only=True)
            try:
                readback = reloaded.active["A1"].value
            finally:
                reloaded.close()
        ref = Interval.exact(value)
        self.require_check(readback, ref)
        self.assertEqual(threshold_check(int(candidate[0] > 1), ref, 1), "PASS")
        self.assertEqual(threshold_check(int(readback > 1), ref, 1), "THRESHOLD_FLIP")

    def test_interval_composition_and_discrete_controls(self):
        point = Interval.exact
        self.assertEqual(Interval(-2, 3) * Interval(-4, 5), Interval(-12, 15))
        self.assertEqual(Interval(2, 6) / Interval(-3, -2), Interval(-3, Fraction(-2, 3)))
        chain = (point(Fraction(1, 3)).ln().exp() + point(1)).sqrt()
        square = chain * chain
        self.assertLess(square.lower, Fraction(4, 3))
        self.assertGreater(square.upper, Fraction(4, 3))
        self.assertEqual(point(0).sqrt(), point(0))
        self.assertTrue(strict_less(Interval(0, 1), Interval(2, 3)))
        self.assertFalse(strict_less(Interval(1, 2), Interval(0, 1)))
        with self.assertRaises(PrecisionUnverified):
            strict_less(Interval(0, 1), Interval(1, 2))
        self.assertEqual(round_integer(point("-2.5")), -2)
        with self.assertRaises(PrecisionUnverified):
            round_integer(Interval(Fraction("1.499"), Fraction("1.501")))
        (rounded,) = self.candidates(["round(x)"], {"x": ["-10.5", "-1.5"]})
        self.assertEqual(rounded, [-11, -2])

    def test_average_rank_and_cross_sectional_missing_mask(self):
        point = Interval.exact
        a, b = [1, 2, 2, 4, None], [4, 1, 3, 2, 5]
        left = average_ranks([point(v) if v is not None else None for v in a])
        right = average_ranks([point(v) if u is not None else None for u, v in zip(a, b, strict=True)])
        self.assertEqual(left, [point(1), point("2.5"), point("2.5"), point(4), None])
        x, y = [value.lower for value in left[:4]], [value.lower for value in right[:4]]
        dx = [value - sum(x) / len(x) for value in x]
        dy = [value - sum(y) / len(y) for value in y]
        product = sum(value**2 for value in dx) * sum(value**2 for value in dy)
        reference = point(sum(p * q for p, q in zip(dx, dy, strict=True))) / point(product).sqrt()
        (corr,) = self.candidates(["cs_rank_corr(a,b)"], {"a": [a], "b": [b]})
        self.assertIsNone(corr[0][-1])
        for value in corr[0][:-1]:
            self.require_check(value, reference)
        with self.assertRaises(PrecisionUnverified):
            average_ranks([Interval(1, 2), Interval(2, 3)])

    def test_calendar_month_end_and_future_lag_guard(self):
        dates = [date.fromisoformat(v) for v in ("2024-01-30", "2024-01-31", "2024-02-29", "2024-03-31")]
        # March 31 -> Feb 29, and Feb 29 -> Jan 31.
        self.assertEqual(calendar_lag_indices(dates, 1), [None, None, 1, 2])
        xs = ["100", "110", "121", "133.1"]
        result = evaluate_many(["cal_pct_change(x,1)"], {"x": xs}, dates=[d.isoformat() for d in dates])[0]
        self.assertTrue(result["ok"], result.get("error"))
        self.assertEqual(result["values"][:2], [None, None])
        for i in (2, 3):
            self.require_check(result["values"][i], Interval.exact(Fraction(xs[i]) / Fraction(xs[i - 1]) - 1))
        self.assertEqual(list(trailing_window(5, 3, offset=1)), [2, 3, 4])
        self.assertIsNone(trailing_window(0, 2))
        self.assertEqual(lagged_pairs(3, 3, 1), [(1, 0), (2, 1), (3, 2)])
        with self.assertRaises(PrecisionUnverified):
            lagged_pairs(3, 3, -1)

    def test_lead_lag_anchor_requires_complete_bilateral_window(self):
        formulas = ["lead_lag_best_lag(a,b,3,1)", "lead_lag_best_corr(a,b,3,1)"]
        a = [0, 1, 3, 2, 4, 3]
        before = self.candidates(formulas, {"a": a, "b": [2, 0, 1, 3, 2, 4]})
        after = self.candidates(formulas, {"a": a, "b": [2, 0, 1, 3, 100, 4]})
        self.assertEqual((before[0][3], after[0][3]), (-1, 1))
        self.assertNotEqual(before[1][3], after[1][3])
        self.assertIsNone(before[0][-1])
        self.assertIsNone(before[1][-1])

    def test_atr_reseeds_with_two_consecutive_true_ranges(self):
        point = Interval.exact
        # True ranges are unavailable until row 2, then 4, 4, 4, 6, missing, 7, 9.
        h = [None, 4, 7, 9, 10, 14, 16, 20, 24]
        low = [None, 2, 3, 5, 6, 8, None, 13, 15]
        c = [None, 3, 5, 7, 9, 11, 14, 17, 21]
        (atr,) = self.candidates(["atr(h,l,c,2)"], {"h": h, "l": low, "c": c})
        ranges = [None, None, point(4), point(4), point(4), point(6), None, point(7), point(9)]
        reference = seeded_average(ranges, 2, point("0.5"))
        self.assertEqual(reference, [None, None, None, point(4), point(4), point(5), None, None, point(8)])
        for value, expected in zip(atr, reference, strict=True):
            if expected is None:
                self.assertIsNone(value)
            else:
                self.require_check(value, expected, atol=0, rtol=0)

    def test_hp_filter_matrix_residual_enclosure(self):
        point = Interval.exact
        first, second = [1, -2, 1, 0], [0, 1, -2, 1]
        matrix = [
            [int(i == j) + 2 * (first[i] * first[j] + second[i] * second[j]) for j in range(4)]
            for i in range(4)
        ]
        x = [1, 3, 2, 6]
        inverse = np.linalg.inv(matrix).tolist()
        center = np.linalg.solve(matrix, x).tolist()
        m = [[point(v) for v in row] for row in matrix]
        rhs = list(map(point, x))
        bounds = linear_solution_bounds(m, rhs, center, inverse)
        trend, cycle = self.candidates(["ts_hp_trend(x,4,2)", "ts_hp_cycle(x,4,2)"], {"x": x})
        exact = [Fraction(v).limit_denominator(1000) for v in center]
        for row, b in zip(matrix, x, strict=True):
            self.assertEqual(sum(a * v for a, v in zip(row, exact, strict=True)), b)
        for bound, v in zip(bounds, exact, strict=True):
            self.assertTrue(bound.lower <= v <= bound.upper)
        self.require_check(trend[-1], bounds[-1])
        self.require_check(cycle[-1], rhs[-1] - bounds[-1])
        with self.assertRaises(PrecisionUnverified):
            linear_solution_bounds(m, rhs, center, np.eye(4).tolist())

    def test_matrix_rank_and_pca_sign_boundaries(self):
        point = Interval.exact
        # Residual zero alone gives no information about uniqueness.
        fixed = [[point(1), point(1)], [point(1), point(1)]]
        with self.assertRaises(PrecisionUnverified):
            linear_solution_bounds(fixed, [point(2), point(2)], [1, 1], [[1, 0], [0, 1]])
        self.assertEqual(orient_principal_loading(point(3), [point(1)], [point(-1), point(0)]), [point(1), point(0)])
        with self.assertRaises(PrecisionUnverified):
            orient_principal_loading(Interval(2, 3), [Interval(1, 2)], [point(1), point(0)])
        with self.assertRaises(PrecisionUnverified):
            orient_principal_loading(point(3), [point(1)], [point(-1), Interval(1, 2)])

    def test_bounded_iteration_requires_enclosures_and_step_budget(self):
        def square(x):
            return Interval.exact(x**2)

        target = Interval.exact(2)
        result = bisect_increasing(square, target, Interval(1, 2), width=Fraction("1e-12"), max_steps=50)
        self.assertLessEqual(result.upper - result.lower, Fraction("1e-12"))
        self.assertLess(result.lower**2, 2)
        self.assertGreater(result.upper**2, 2)
        with self.assertRaisesRegex(PrecisionUnverified, "step limit"):
            bisect_increasing(square, target, Interval(1, 2), width=Fraction("1e-12"), max_steps=5)
        with self.assertRaisesRegex(PrecisionUnverified, "root bracket"):
            bisect_increasing(square, target, Interval(2, 3), width=Fraction("1e-12"), max_steps=50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
