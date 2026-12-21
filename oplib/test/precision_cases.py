#!/usr/bin/env python3
"""Precision regression cases with independent references for fixed inputs."""

import math
import sys
import tempfile
import unittest
from dataclasses import dataclass
from decimal import Context, Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from quant_oplib import evaluate_many


ATOL = Fraction("1e-12")
RTOL = Fraction("1e-10")


@dataclass(frozen=True)
class Interval:
    lower: Fraction
    upper: Fraction

    @classmethod
    def exact(cls, value):
        value = Fraction(value)
        return cls(value, value)

    def abs_bounds(self):
        closest = 0 if self.lower <= 0 <= self.upper else min(abs(self.lower), abs(self.upper))
        return closest, max(abs(self.lower), abs(self.upper))


def error_check(candidate, reference, *, atol=ATOL, rtol=RTOL):
    """Apply the sufficient pass and fail tests using exact rational comparisons."""
    if candidate is None:
        return "PRECISION_FAIL", None, None
    # JSON may deserialize a Number as int. Convert back to binary64 before extracting it.
    value = Fraction.from_float(float(candidate))
    error_min, error_max = Interval(reference.lower - value, reference.upper - value).abs_bounds()
    ref_min, ref_max = reference.abs_bounds()
    if error_max <= atol + rtol * ref_min:
        return "PASS", error_min, error_max
    if error_min > atol + rtol * ref_max:
        return "PRECISION_FAIL", error_min, error_max
    return "UNVERIFIED", error_min, error_max


def threshold_check(candidate, reference, boundary):
    if reference.lower > boundary:
        expected = 1
    elif reference.upper <= boundary:
        expected = 0
    else:
        return "THRESHOLD_UNCERTAIN"
    return "PASS" if candidate == expected else "THRESHOLD_FLIP"


def divide_reference(numerator, denominator):
    if denominator.lower == denominator.upper == 0:
        return "DOMAIN_ERROR", None
    if denominator.lower <= 0 <= denominator.upper:
        return "DOMAIN_UNCERTAIN", None
    endpoints = (numerator / denominator.lower, numerator / denominator.upper)
    return "DEFINED", Interval(min(endpoints), max(endpoints))


def decimal_bounds(method, value):
    # Decimal's exp, ln and sqrt round to nearest. One adjacent decimal on
    # either side encloses the exact value at this precision.
    context = Context(prec=64)
    rounded = getattr(context, method)(value)
    return Interval(Fraction(context.next_minus(rounded)), Fraction(context.next_plus(rounded)))


class PrecisionCases(unittest.TestCase):
    def candidates(self, formulas, columns):
        results = evaluate_many(formulas, columns)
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
        naive, stable = self.candidates(["log(1 + x)", "log1p(x)"], {"x": ["1e-16"]})
        reference = decimal_bounds("ln", Decimal("1.0000000000000001"))
        # The default absolute tolerance is much larger than this entire signal.
        self.require_check(naive[0], reference, "PRECISION_FAIL", atol=Fraction("1e-30"))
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
        self.require_check(log[2], decimal_bounds("ln", Decimal("1e-300")), atol=0)
        for result in (sqrt, pow_):
            self.require_check(result[2], Interval.exact("1e-150"), atol=0)

    def test_exponential_overflow_and_underflow(self):
        (values,) = self.candidates(["exp(x)"], {"x": ["710", "-750", "0"]})
        self.require_check(values[0], decimal_bounds("exp", Decimal(710)), "PRECISION_FAIL")
        ref = decimal_bounds("exp", Decimal(-750))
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

    def test_nearly_constant_zscore_exposes_rounded_mean(self):
        (result,) = self.candidates(["ts_zscore(x, 2)"], {"x": ["10000000000000000", "10000000000000002"]})
        # Centered samples are -1 and 1, giving sample variance 2.
        ref = decimal_bounds("sqrt", Decimal("0.5"))
        self.assertIsNone(result[0])
        self.require_check(result[1], ref, "PRECISION_FAIL")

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
        self.assertEqual(perturbed[split:], [None] * (length - split))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
