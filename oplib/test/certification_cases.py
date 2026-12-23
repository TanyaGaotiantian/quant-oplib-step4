"""End-to-end numerical certification and publication regression tests."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from quant_oplib import evaluate_formula, evaluate_many, generate_formula_tree
from offline.certification import (
    CertificationPolicy, certification_catalog, certified_evaluate_formula,
    certified_evaluate_many, inspect_formula_precision,
)
from offline.certification_excel import HEADERS, certified_evaluate_excel


def context(n, names=("x",), axis=None):
    dates = axis or [(date(2025, 1, 1) + timedelta(i)).isoformat() for i in range(n)]
    return {"dates": dates, "available_at": {name: dates for name in names}}


def write_fixture(path, values, ready=None):
    book = Workbook()
    book.active.append(HEADERS)
    for i, v in enumerate(values):
        day = (date(2025, 1, 1) + timedelta(i)).isoformat()
        book.active.append([day, v, ready[i] if ready else day])
    book.save(path)
    book.close()


class CertificationCases(unittest.TestCase):
    def test_python_modes_and_shared_window_contract(self):
        data = {"x": [0, 1, 3]}
        ctx = context(3)
        research = evaluate_formula("1/x", data, mode="research")
        self.assertEqual([row["status"] for row in research["rows"]], ["NON_FINITE", "CANDIDATE", "CANDIDATE"])
        inspected = inspect_formula_precision("1/x", data, **ctx)
        self.assertFalse(inspected["certified"])
        self.assertEqual(inspected["candidate_values"][:2], [None, 1])
        self.assertEqual(inspected["rows"][0]["status"], "DOMAIN_ERROR")
        self.assertEqual(inspected["rows"][1]["relative_error_max"], "0")
        for mode in ("precision", "strict"):
            result = certified_evaluate_formula("ema(x,2)", data, **ctx, mode=mode, allowed_windows=[3])
            self.assertEqual(result["status"], "INPUT_ERROR")
        self.assertTrue(generate_formula_tree("ts_mean(x,2)", ["x"])["complete"])

    def test_actual_entry_recovery_and_discrete_gate(self):
        formulas = ["(x+1)-x", "threshold((x+1)-x,0.5)", "round(x,0.5)"]
        data = {"x": ["10000000000000000"]}
        raw = evaluate_many(formulas, data)
        self.assertTrue(raw[0]["ok"])
        self.assertNotIn("certified", raw[0])
        self.assertEqual(raw[0]["values"], [0])
        good, flip, pending = certified_evaluate_many(formulas, data, **context(1))
        self.assertEqual(
            (good["values"], good["rows"][0]["initial_status"]),
            ([1.0], "PRECISION_FAIL"),
        )
        self.assertTrue(good["certified"])
        self.assertEqual(flip["status"], "THRESHOLD_FLIP")
        self.assertFalse(flip["certified"])
        self.assertEqual(flip["values"], [])
        self.assertEqual((pending["status"], pending["values"]), ("INPUT_ERROR", []))
        self.assertTrue(
            any(node["local_rounding_error_max"] == "1" for node in good["audit"])
        )

    def test_exact_formula_literals_and_input_representation(self):
        data = {"x": ["10000000000000001"]}
        ctx = context(1)
        result = certified_evaluate_formula("x-10000000000000000", data, **ctx)
        self.assertEqual(result["values"], [1])
        self.assertEqual(
            next(a for a in result["audit"] if a["op"] == "symbol")[
                "representation_error_max"
            ],
            "1",
        )
        answer = certified_evaluate_formula(
            "1.000000000000000000001-1",
            data,
            **ctx,
            policy=CertificationPolicy(atol="0"),
        )
        self.assertEqual(answer["values"], [1e-21])
        literal = next(
            a for a in answer["audit"] if a["source"] == "1.000000000000000000001"
        )
        self.assertEqual(
            literal["representation_error_max"], "1/1000000000000000000000"
        )

    def test_formal_boundary_error_categories(self):
        data = {"x": ["0", "1e-16", None, "-1"]}
        squeeze = certified_evaluate_many(
            ["1/x", "log(x)", "sqrt(x)", "sma(x,2)", "div(1,x)", "safe_div(1,x)"],
            data,
            **context(4),
        )
        self.assertEqual(
            [r["status"] for r in squeeze[0]["rows"]],
            ["DOMAIN_ERROR", "PASS", "INPUT_MISSING", "PASS"],
        )
        self.assertEqual(squeeze[1]["rows"][-1]["status"], "DOMAIN_ERROR")
        self.assertEqual(squeeze[2]["rows"][0]["value"], 0)
        self.assertEqual(squeeze[3]["rows"][0]["status"], "WARMUP")
        self.assertEqual(
            [x["rows"][0]["status"] for x in squeeze[4:]],
            ["DOMAIN_ERROR", "DOMAIN_ERROR"],
        )
        uncertain = certified_evaluate_formula(
            "1/x", {"x": ["0.000001"]}, **context(1), uncertainty={"x": "0.000002"}
        )
        self.assertEqual(uncertain["status"], "DOMAIN_UNCERTAIN")
        exponent = certified_evaluate_formula("exp(x)", {"x": ["710"]}, **context(1))
        self.assertEqual(exponent["status"], "NUMERIC_INSTABILITY")

    def test_confirmed_rounding_and_reference_trace(self):
        data = {"x": ["-10.5", "-1.005", "1.005"]}
        raw, scaled = certified_evaluate_many(
            ["round(x)", "round(x,2)"], data, **context(3)
        )
        self.assertEqual(raw["values"], [-11, -1, 1])
        self.assertEqual(scaled["values"], [-10.5, -1.01, 1.01])
        smooth = certified_evaluate_formula(
            "sma(x,2)",
            data,
            **context(3),
            policy=CertificationPolicy(max_primitive_trace=3),
        )
        self.assertEqual(len(smooth["primitive_trace"]), 3)
        self.assertTrue(smooth["primitive_trace_truncated"])
        self.assertTrue(
            all(event["dsl_node"] is not None for event in smooth["primitive_trace"])
        )

    def test_formal_no_selected_pairs_never_publish(self):
        data = {"x": [1, 2, 4, 5], "y": [3, 5, 2, 8]}
        r = certified_evaluate_formula(
            "conditional_corr(x,y,gt(x,10),3)", data, **context(4, ("x", "y"))
        )
        self.assertEqual(r["status"], "DOMAIN_ERROR")
        self.assertEqual(r["values"], [])

    def test_row_windows_and_calendar_month_end(self):
        dates = ["2024-01-30", "2024-01-31", "2024-02-29", "2024-03-31"]
        data = {"x": [10, 20, 30, 60], "y": [1, 2, 3, 4]}
        lag, total, calendar, sample, population = certified_evaluate_many(
            ["delay(x,2)", "ts_sum(x,2)", "cal_lag(x,1)",
             "rolling_cov(x,y,2)", "rolling_cov(x,y,2,0)"],
            data, **context(4, ("x", "y"), dates),
        )
        for result, expected in [(lag, [None, None, 10, 20]),
                                 (total, [None, 30, 50, 90]),
                                 (calendar, [None, None, 20, 30]),
                                 (sample, [None, 5, 5, 15]),
                                 (population, [None, 2.5, 2.5, 7.5])]:
            self.assertTrue(result["certified"], result["status"])
            self.assertEqual(result["values"], expected)

    def test_recursive_reseeding_status_and_availability(self):
        data = {"x": [None, 2, 4, None, 8, 12, 16]}
        ctx = context(7)
        ctx["available_at"]["x"] = list(ctx["dates"])
        ctx["available_at"]["x"][4] = "2025-01-09"
        ema, ewma, kalman, holt, rsi = certified_evaluate_many(
            ["ema(x,2)", "ewma(x,0.5)", "ts_kalman(x,1,1)",
             "ts_holt(x,0.5,0.5)", "rsi(x,2)"], data, **ctx,
        )
        self.assertEqual(ema["values"], [None, None, 3, None, None, 10, 14])
        self.assertEqual([r["status"] for r in ema["rows"]],
                         ["INPUT_MISSING", "WARMUP", "PASS", "INPUT_MISSING", "WARMUP", "PASS", "PASS"])
        self.assertEqual(ema["rows"][5]["available_at"], "2025-01-09T00:00:00+00:00")
        self.assertEqual(ewma["values"], [None, 2, 3, None, 8, 10, 13])
        self.assertEqual(kalman["values"][:6], [None, 2, 3, None, 8, 10])
        self.assertEqual(holt["values"], data["x"])
        self.assertEqual(rsi["values"], [None, None, None, None, None, None, 100])
        for result in (ema, ewma, kalman, holt, rsi):
            self.assertTrue(result["certified"], result["status"])

    def test_input_uncertainty_and_hypothetical_stress_are_distinct(self):
        data = {"x": ["1.0000000000001"]}
        nominal = certified_evaluate_formula("threshold(x,1)", data, **context(1))
        self.assertEqual(nominal["values"], [1])
        self.assertEqual(nominal["stress"][0]["status"], "THRESHOLD_UNCERTAIN")
        uncertain = certified_evaluate_formula(
            "threshold(x,1)", data, **context(1), uncertainty={"x": "1e-12"}
        )
        self.assertEqual(uncertain["status"], "THRESHOLD_UNCERTAIN")
        self.assertEqual(
            next(a for a in uncertain["audit"] if a["op"] == "symbol")[
                "input_uncertainty_max"
            ],
            "1/1000000000000",
        )

    def test_dynamic_availability_and_signed_lead_lag(self):
        data = {"x": [0, 1, 3, 2, 4, 3], "y": [2, 0, 1, 3, 2, 4]}
        ctx = context(6, ("x", "y"))
        formulas = ["lead_lag_best_lag(x,y,3,1)", "lead_lag_best_corr(x,y,3,1)"]
        results = certified_evaluate_many(formulas, data, **ctx)
        for r in results:
            self.assertEqual(r["rows"][3]["available_at"], "2025-01-05T00:00:00+00:00")
            self.assertEqual(r["rows"][-1]["status"], "AWAITING_DATA")
            self.assertIsNone(r["rows"][-1]["value"])
        self.assertEqual(results[0]["rows"][3]["candidate"], -1)
        late = certified_evaluate_many(formulas, data, decision_at=ctx["dates"], **ctx)
        self.assertEqual(late[0]["rows"][3]["status"], "LOOKAHEAD_ERROR")
        self.assertEqual(late[0]["values"], [])
        snap = certified_evaluate_formula(
            "sma(x,2)",
            {"x": [1, 3]},
            dates=ctx["dates"][:2],
            available_at={"x": [ctx["dates"][2], ctx["dates"][1]]},
            decision_at=ctx["dates"][:2],
        )
        self.assertEqual(snap["rows"][1]["status"], "LOOKAHEAD_ERROR")
        computed = certified_evaluate_formula(
            "x",
            {"x": [1]},
            **context(1),
            computed_at="2025-01-02",
            decision_at="2025-01-01",
        )
        self.assertEqual(computed["status"], "LOOKAHEAD_ERROR")

    def test_selected_branch_availability_and_basic_arithmetic(self):
        date0 = "2025-01-01"
        result = certified_evaluate_formula(
            "if(x>0,ln(exp(1))+sin(0.5)+cos(0),y)",
            {"x": [1], "y": [20]},
            dates=[date0],
            available_at={"x": [date0], "y": ["2025-01-02"]},
            decision_at=date0,
        )
        self.assertTrue(result["certified"], result.get("reason"))
        self.assertAlmostEqual(result["values"][0], 2 + math.sin(0.5))
        self.assertEqual(result["rows"][0]["available_at"], "2025-01-01T00:00:00+00:00")
        tied_output = certified_evaluate_formula(
            "ifelse((x+1)-x,1,1)", {"x": ["10000000000000000"]}, **context(1)
        )
        self.assertEqual(tied_output["status"], "THRESHOLD_FLIP")
        self.assertEqual(tied_output["values"], [])

    def test_indicators_and_long_recurrence(self):
        n = 220
        values = [str(100 + (i % 7)) for i in range(n)]
        data = {"x": values}
        results = certified_evaluate_many(
            ["ema(x,5)", "rsi(x,5)", "macd_hist(x,3,7,2)"], data, **context(n)
        )
        for r in results:
            self.assertTrue(r["certified"], r.get("reason"))
            self.assertIsNotNone(r["values"][-1])
        self.assertLess(abs(results[0]["values"][-1] - 104.9519), 3)

    def test_normal_precision_escalation_and_pca(self):
        ctx = context(5, ("x", "y"))
        data = {"x": [1, 2, 3, 4, 5], "y": [5, 2, 4, 3, 1]}
        normal = certified_evaluate_formula(
            "normal_score(0.975)",
            data,
            **ctx,
            policy=CertificationPolicy(atol="2e-15", rtol="0", stress_rtol="0"),
        )
        self.assertTrue(normal["certified"], normal)
        self.assertGreater(len(normal["precision_stages"]), 1)
        self.assertAlmostEqual(normal["values"][0], 1.959963984540054, places=12)
        pca = certified_evaluate_formula("pca_score(5,x,y)", data, **ctx)
        self.assertTrue(pca["certified"], pca.get("reason"))
        separated = {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [1, 3, 2, 5, 4, 7],
            "z": [2, 3, 2, 4, 6, 7],
        }
        three = certified_evaluate_formula(
            "pca_score(6,x,y,z)", separated, **context(6, ("x", "y", "z"))
        )
        self.assertTrue(three["certified"], three.get("reason"))
        tail = certified_evaluate_formula(
            "norm_cdf(-12)",
            data,
            **ctx,
            policy=CertificationPolicy(atol="0", rtol="1e-10"),
        )
        self.assertTrue(tail["certified"], tail.get("reason"))
        tie = certified_evaluate_formula(
            "pca_score(4,x,y)",
            {"x": [-1, -1, 1, 1], "y": [-1, 1, -1, 1]},
            **context(4, ("x", "y")),
        )
        self.assertEqual(tie["status"], "NUMERIC_INSTABILITY")
        self.assertEqual(tie["values"], [])

    def test_panel_regression_and_near_singular_boundary(self):
        panel = {
            "y": [[4, 6, 7, 9, 15]],
            "a": [[1, 0, 2, 1, 3]],
            "b": [[2, 1, 0, 5, 1]],
        }
        available = {k: [["2025-01-01"] * 5] for k in panel}
        opts = {"dates": ["2025-01-01"], "available_at": available}
        r = certified_evaluate_formula("cs_resid2(y,a,b)", panel, **opts)
        self.assertTrue(r["certified"], r.get("reason"))
        expected = np.array([4, 6, 7, 9, 15])
        A = np.column_stack([np.ones(5), panel["a"][0], panel["b"][0]])
        fit = A @ np.linalg.lstsq(A, expected, rcond=None)[0]
        np.testing.assert_allclose(r["values"][0], expected - fit, atol=1e-12)
        singular = certified_evaluate_formula(
            "cs_resid2(y,a,b)", {**panel, "b": panel["a"]}, **opts
        )
        self.assertIn(
            singular["status"], {"NUMERIC_INSTABILITY", "INPUT_ERROR", "UNVERIFIED"}
        )
        self.assertFalse(singular["certified"])

    def test_excel_fail_closed_real_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = Path(directory)
            raw = paths / "input.xlsx"
            write_fixture(raw, ["1.0000000000000002"])
            numeric = paths / "numeric.xlsx"
            result = certified_evaluate_excel(
                "x", {"x": raw}, numeric, thresholds=["1"]
            )
            self.assertEqual(result["status"], "THRESHOLD_FLIP")
            self.assertFalse(numeric.exists())
            self.assertTrue(numeric.with_suffix(".audit.json").exists())
            exact = paths / "text.xlsx"
            result = certified_evaluate_excel(
                "x", {"x": raw}, exact, thresholds=["1"], text_storage=True
            )
            self.assertTrue(result["published"], result.get("reason"))
            book = load_workbook(exact, read_only=True)
            try:
                self.assertEqual(tuple(next(book.active.values)), HEADERS)
            finally:
                book.close()
            source = paths / "signal.xlsx"
            write_fixture(source, ["10000000000000000"])
            blocked = paths / "blocked.xlsx"
            failed = certified_evaluate_excel(
                "threshold((x+1)-x,0.5)", {"x": source}, blocked
            )
            self.assertFalse(failed["published"])
            self.assertFalse(blocked.exists())
            warm = paths / "warmup.xlsx"
            write_fixture(warm, ["1", "3", "5"])
            rolling = paths / "rolling.xlsx"
            self.assertTrue(
                certified_evaluate_excel("sma(x,2)", {"x": warm}, rolling)["published"]
            )
            book = load_workbook(rolling, read_only=True)
            try:
                self.assertEqual(
                    list(book.active.values)[1], ("2025-01-01", None, None)
                )
            finally:
                book.close()

    def test_node_cli_and_resource_budget(self):
        req = {"formula": "x + 1", "columns": {"x": ["1.1"]}, **context(1)}
        p = subprocess.run(
            ["node", str(ROOT / "test" / "offline" / "cli.mjs")],
            input=json.dumps(req),
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(json.loads(p.stdout)["values"], [2.1])
        tiny = certified_evaluate_formula(
            "sma(x,2)",
            {"x": [1, 2, 3]},
            **context(3),
            policy=CertificationPolicy(max_work=3),
        )
        self.assertEqual(tiny["status"], "UNVERIFIED")
        self.assertEqual(tiny["values"], [])
        bad = certified_evaluate_formula(
            "x+1", {"x": [1]}, dates=["2025-01-01"], available_at={}
        )
        self.assertEqual(bad["status"], "INPUT_ERROR")
        operators = certification_catalog()
        self.assertEqual(len({p["name"] for p in operators}), 235)
        self.assertTrue(
            all(p["reason"] for p in operators if not p["independent_reference"])
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
