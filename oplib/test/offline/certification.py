"""Public execution gate for certified formulas and batches."""

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from math import isfinite

from quant_oplib import NODE, OPLIB_DIR, catalog
from pathlib import Path
from .certification_inputs import decimal_fraction, prepare, stress_columns, timestamp
from .certification_reference import (
    DISCRETE,
    POINT,
    Cell,
    P,
    ReferenceGraph,
    ReferenceIssue,
    attempt,
    control_for,
    controls_for,
    point_op,
)
from .precision_controls import error_check

NON_OUTPUT = {"WARMUP", "INPUT_MISSING", "AWAITING_DATA"}


def relative_bounds(low, high, reference):
    if low is None or reference.bound is None:
        return None, None
    least, greatest = reference.bound.abs_bounds()
    return str(low / greatest) if greatest else None, str(high / least) if least else None


@dataclass(frozen=True)
class CertificationPolicy:
    atol: object = "1e-12"
    rtol: object = "1e-10"
    digits: tuple = (34, 64, 128)
    max_cells: int = 50_000
    max_work: int = 400_000
    max_trace_cells: int = 100_000
    max_primitive_trace: int = 512
    candidate_timeout: float = 25
    recover: bool = True
    stress_atol: object = "0"
    stress_rtol: object = "1e-12"


def numeric(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def report_time(value):
    return value.isoformat() if value is not None else None


def bounds(c):
    return [str(c.bound.lower), str(c.bound.upper)] if c.bound is not None else None


def point_binary(value):
    return (
        Cell(P(float(value)))
        if numeric(value)
        else Cell(state="INPUT_MISSING", reason="candidate unavailable")
    )


def tolerance(policy):
    if not isinstance(policy, CertificationPolicy):
        raise ReferenceIssue("INPUT_ERROR", "policy must be a CertificationPolicy")
    precision = policy.digits
    if (
        not precision
        or len(precision) > 5
        or any(type(p) is not int or not 16 <= p <= 256 for p in precision)
    ):
        raise ReferenceIssue(
            "INPUT_ERROR",
            "reference precision stages must be integer digits in [16,256]",
        )
    if any(a >= b for a, b in zip(precision, precision[1:])):
        raise ReferenceIssue("INPUT_ERROR", "reference precision stages must increase")
    for v, m in [
        (policy.max_cells, 500_000),
        (policy.max_work, 2_000_000),
        (policy.max_trace_cells, 500_000),
    ]:
        if type(v) is not int or not 1 <= v <= m:
            raise ReferenceIssue(
                "INPUT_ERROR", "resource budget exceeds supported bounds"
            )
    if (
        type(policy.max_primitive_trace) is not int
        or not 0 <= policy.max_primitive_trace <= 20_000
    ):
        raise ReferenceIssue(
            "INPUT_ERROR", "primitive trace limit must be from 0 to 20000"
        )
    if (
        not isinstance(policy.candidate_timeout, (int, float, Decimal))
        or not 0 < policy.candidate_timeout <= 120
    ):
        raise ReferenceIssue(
            "INPUT_ERROR", "candidate timeout must be positive and at most 120 seconds"
        )
    limits = [
        decimal_fraction(getattr(policy, name))
        for name in ("atol", "rtol", "stress_atol", "stress_rtol")
    ]
    if any(t < 0 for t in limits):
        raise ReferenceIssue(
            "INPUT_ERROR", "tolerances and stress magnitudes must be nonnegative"
        )
    return limits


def failed(formula_id, expr, state, reason):
    return {
        "id": formula_id,
        "formula": expr,
        "status": state,
        "reason": reason,
        "certified": False,
        "values": [],
        "rows": [],
    }


def selected(value, t, entity):
    if isinstance(value, list):
        item = value[t]
        return item[entity] if isinstance(item, list) else item
    return value


def case_for(candidate, reference, atol, rtol):
    if reference.bound is None:
        if reference.state in NON_OUTPUT and numeric(candidate):
            return "PRECISION_FAIL", None, None
        return reference.state, None, None
    if not numeric(candidate):
        state = (
            "NUMERIC_INSTABILITY"
            if candidate in (None, "NaN", "Infinity", "-Infinity")
            else "PRECISION_FAIL"
        )
        return state, None, None
    if reference.discrete:
        if reference.bound.lower != reference.bound.upper:
            return "THRESHOLD_UNCERTAIN", None, None
        # The exact rank or rounded decimal is encoded in binary64 once.
        return (
            "PASS"
            if float(candidate) == float(reference.bound.lower)
            else "THRESHOLD_FLIP",
            None,
            None,
        )
    return error_check(candidate, reference.bound, atol=atol, rtol=rtol)


def candidate_batch(formulas, carriers, dates, config, entities, allowed_windows):
    request = {
        "action": "certification_candidates",
        "formulas": formulas,
        "columns": carriers,
        "dates": [x.isoformat() for x in dates],
        "T": len(dates),
        "cells": len(dates) * entities,
        "maxTraceCells": config.max_trace_cells,
        "allowedWindows": allowed_windows,
    }
    proc = subprocess.run(
        [NODE, str(Path(__file__).with_name("worker.mjs"))],
        input=json.dumps(request, allow_nan=False) + "\n",
        text=True,
        capture_output=True,
        timeout=float(config.candidate_timeout),
    )
    envelope = json.loads(proc.stdout)
    if proc.returncode or not envelope.get("ok"):
        raise RuntimeError(envelope.get("error", proc.stderr[:500]))
    return envelope["results"]


def initial_rows(candidate, evaluated, dates, deadlines, completed, atol, rtol):
    attempted = []
    plan = candidate["plan"]
    trace = candidate["trace"]
    spans = evaluated[plan["root"]]
    for t, day in enumerate(dates):
        ref = spans[t] if isinstance(spans, list) else spans
        cand = candidate["values"][t]
        refs = ref if isinstance(ref, list) else [ref]
        actual = cand if isinstance(cand, list) else [cand]
        if len(refs) != len(actual):
            refs = [
                Cell(state="UNVERIFIED", reason="reference and candidate shapes differ")
            ] * len(actual)
        group = []
        for j, (original, c) in enumerate(zip(actual, refs)):
            value = original
            status, low, high = case_for(value, c, atol, rtol)
            note = c.reason
            if status == "THRESHOLD_FLIP" and note is None:
                note = "candidate rank, integer or signal differs from the independent result"
            if (
                deadlines[t] is not None
                and c.ready is not None
                and c.ready > deadlines[t]
            ):
                status, note = (
                    "LOOKAHEAD_ERROR",
                    "a dependency becomes available after the decision",
                )
            root_trace = selected(trace[plan["root"]], t, j)
            if (
                c.bound is not None
                and original is None
                and root_trace in {"Infinity", "-Infinity", "NaN"}
                and status == "NUMERIC_INSTABILITY"
            ):
                note = "candidate overflow or undefined intermediate with finite mathematical reference"
            if (
                status in {"PASS", "PRECISION_FAIL", "NUMERIC_INSTABILITY"}
                and not c.discrete
            ):
                for node in plan["nodes"]:
                    if node["op"] == "ifelse":
                        condition = node["args"][0]
                        ref_condition = selected(evaluated[condition], t, j).bound
                        actual_condition = selected(trace[condition], t, j)
                        if ref_condition is not None and numeric(actual_condition):
                            certain = (
                                ref_condition.lower > 0
                                or ref_condition.upper < 0
                                or ref_condition == P(0)
                            )
                            if certain and bool(actual_condition) != (
                                ref_condition != P(0)
                            ):
                                status, note = (
                                    "THRESHOLD_FLIP",
                                    f"branch differs at node {node['id']}",
                                )
                                break
                    if node["op"] in DISCRETE:
                        evidence = selected(evaluated[node["id"]], t, j)
                        trace_value = selected(trace[node["id"]], t, j)
                        if (
                            evidence.discrete
                            and case_for(trace_value, evidence, atol, rtol)[0]
                            == "THRESHOLD_FLIP"
                        ):
                            status, note = (
                                "THRESHOLD_FLIP",
                                f"discrete output differs at node {node['id']}",
                            )
                            break
            ready = max(
                (s for s in (c.ready, completed) if s is not None), default=None
            )
            if (
                deadlines[t] is not None
                and completed is not None
                and completed > deadlines[t]
            ):
                status, note = (
                    "LOOKAHEAD_ERROR",
                    "calculation completes after the decision",
                )
            relative_low, relative_high = relative_bounds(low, high, c)
            group.append(
                {
                    "date": day.isoformat(),
                    "entity": j,
                    "status": status,
                    "candidate": original,
                    "value": value if status == "PASS" else None,
                    "reference": bounds(c),
                    "error_min": str(low) if low is not None else None,
                    "error_max": str(high) if high is not None else None,
                    "relative_error_min": relative_low,
                    "relative_error_max": relative_high,
                    "reason": note,
                    "available_at": report_time(ready),
                    "discrete": c.discrete,
                }
            )
        attempted.append(group if isinstance(cand, list) else group[0])
    return attempted


def flatten_rows(records):
    for entry in records:
        yield from entry if isinstance(entry, list) else [entry]


def audit_nodes(candidate, evaluated, snapshots, digits, atol, rtol):
    audit = []
    plan = candidate["plan"]
    trace = candidate["trace"]
    for node in plan["nodes"]:
        ix = node["id"]
        computed = evaluated[ix]
        op = node["op"]
        candidate_node = trace[ix]
        # Preserve the compact graph, with row/asset audit entries on each node.
        shape = computed if isinstance(computed, list) else [computed]
        for i, row in enumerate(shape):
            for j, c in enumerate(row if isinstance(row, list) else [row]):
                value = selected(candidate_node, i, j)
                deps = [selected(evaluated[k], i, j) for k in node["args"]]
                binary = [selected(trace[k], i, j) for k in node["args"]]
                status, _, error = case_for(value, c, atol, rtol)
                local = None
                if op in POINT and all(numeric(x) for x in binary) and numeric(value):
                    value_of_operation = attempt(
                        lambda: point_op(op, [point_binary(x) for x in binary], digits),
                        [],
                    )
                    if value_of_operation.bound is not None:
                        local = (
                            value_of_operation.bound - P(float(value))
                        ).abs_bounds()[1]
                propagation = None
                amplification = None
                if local is not None and error is not None:
                    # Bound the movement from binary inputs to reference inputs
                    # before the node's final rounding.
                    propagation = (c.bound - value_of_operation.bound).abs_bounds()[1]
                    upstream = max(
                        (
                            (dep.bound - P(float(v))).abs_bounds()[1]
                            for dep, v in zip(deps, binary)
                            if dep.bound is not None and numeric(v)
                        ),
                        default=0,
                    )
                    if upstream:
                        amplification = propagation / upstream
                cancellation = None
                if (
                    op == "-"
                    and len(deps) == 2
                    and all(a.bound is not None for a in deps)
                    and c.bound is not None
                ):
                    denominator = c.bound.abs_bounds()[0]
                    if denominator:
                        cancellation = (
                            sum(a.bound.abs_bounds()[1] for a in deps) / denominator
                        )
                source = node.get("literal")
                if op == "symbol":
                    source = selected(snapshots[node["symbol"]], i, j)
                representation = None
                uncertainty = None
                if (
                    source is not None
                    and op in {"constant", "symbol"}
                    and numeric(value)
                ):
                    source_exact = (
                        Fraction.from_float(float.fromhex(source))
                        if source.startswith(("0x", "-0x"))
                        else Fraction(source)
                    )
                    representation = abs(
                        source_exact - Fraction.from_float(float(value))
                    )
                    if c.bound is not None:
                        uncertainty = (c.bound - P(source_exact)).abs_bounds()[1]
                audit.append(
                    {
                        "node": ix,
                        "op": op,
                        "dependencies": node["args"],
                        "row": i if isinstance(computed, list) else None,
                        "entity": j,
                        "input_values": binary,
                        "input_intervals": [bounds(d) for d in deps],
                        "source": source,
                        "candidate": value,
                        "reference": bounds(c),
                        "status": status,
                        "reason": c.reason,
                        "available_at": report_time(c.ready),
                        "representation_error_max": str(representation)
                        if representation is not None
                        else None,
                        "input_uncertainty_max": str(uncertainty)
                        if uncertainty is not None
                        else None,
                        "local_rounding_error_max": str(local)
                        if local is not None
                        else None,
                        "propagated_error_max": str(propagation)
                        if propagation is not None
                        else None,
                        "observed_amplification_upper_ratio": str(amplification)
                        if amplification is not None
                        else None,
                        "subtraction_condition_upper": str(cancellation)
                        if cancellation is not None
                        else None,
                        "cumulative_error_max": str(error)
                        if error is not None
                        else None,
                    }
                )
    return audit


def run_formula(
    request,
    candidate,
    dates,
    deadlines,
    columns,
    source,
    config,
    limits,
    completed,
    budget,
):
    ident, expr = request["id"], request["expr"]
    if not candidate["ok"]:
        error = candidate["error"]
        return failed(
            ident,
            expr,
            "UNVERIFIED"
            if error["code"] in {"E_CERT_LIMIT", "E_CANDIDATE"}
            else "INPUT_ERROR",
            error["message"],
        ), 0
    atol, rtol, stress_abs, stress_rel = limits
    plan = candidate["plan"]
    for node in plan["nodes"]:
        node["controls"] = controls_for(node["op"])
    executed = 0
    stages = []
    for digits in config.digits:
        engine = ReferenceGraph(
            columns, dates, digits, budget - executed, config.max_primitive_trace
        )
        try:
            reference = engine.evaluate(plan)
        except ReferenceIssue as exc:
            return failed(ident, expr, exc.state, exc.reason), executed + engine.steps
        evaluated = initial_rows(
            candidate, reference, dates, deadlines, completed, atol, rtol
        )
        executed += engine.steps
        states = {r["status"] for r in flatten_rows(evaluated)}
        stages.append({"digits": digits, "states": sorted(states)})
        if not states.intersection(
            {"UNVERIFIED", "DOMAIN_UNCERTAIN", "THRESHOLD_UNCERTAIN"}
        ):
            break
        if executed >= budget:
            break
    eligible = {"PRECISION_FAIL", "NUMERIC_INSTABILITY"}
    if (
        config.recover
        and executed < budget
        and any(
            r["status"] in eligible and not r["discrete"]
            for r in flatten_rows(evaluated)
        )
    ):
        # Re-run the independent graph at the highest requested precision and
        # apply the same deadline, branch and output checks to replacements.
        replay = ReferenceGraph(columns, dates, config.digits[-1], budget - executed)
        try:
            rechecked = replay.evaluate(plan)
            root = rechecked[plan["root"]]
            replacement = [
                list(v) if isinstance(v, list) else v for v in candidate["values"]
            ]
            proposed = set()
            for i, group in enumerate(evaluated):
                for r in group if isinstance(group, list) else [group]:
                    if r["status"] not in eligible or r["discrete"]:
                        continue
                    j = r["entity"]
                    output = selected(root, i, j)
                    if output.bound is None:
                        continue
                    try:
                        guess = float((output.bound.lower + output.bound.upper) / 2)
                    except OverflowError:
                        continue
                    if not numeric(guess):
                        continue
                    if isinstance(replacement[i], list):
                        replacement[i][j] = guess
                    else:
                        replacement[i] = guess
                    proposed.add((i, j))
            checked = initial_rows(
                {**candidate, "values": replacement},
                rechecked,
                dates,
                deadlines,
                completed,
                atol,
                rtol,
            )
            accepted = 0
            for i, group in enumerate(evaluated):
                for r in group if isinstance(group, list) else [group]:
                    j = r["entity"]
                    if (i, j) not in proposed:
                        continue
                    verification = selected(checked, i, j)
                    if verification["status"] == "PASS":
                        r.update(
                            initial_status=r["status"],
                            status="PASS",
                            value=verification["value"],
                            recovered=True,
                            recovery_method="independent reference midpoint, full graph rechecked",
                            reference=verification["reference"],
                            available_at=verification["available_at"],
                            error_min=verification["error_min"],
                            error_max=verification["error_max"],
                            relative_error_min=verification["relative_error_min"],
                            relative_error_max=verification["relative_error_max"],
                            reason=None,
                        )
                        accepted += 1
            stages.append(
                {
                    "digits": config.digits[-1],
                    "purpose": "recovery_recheck",
                    "accepted": accepted,
                }
            )
        except ReferenceIssue as exc:
            stages.append(
                {
                    "digits": config.digits[-1],
                    "purpose": "recovery_recheck",
                    "status": exc.state,
                    "reason": exc.reason,
                }
            )
        executed += replay.steps
    stress_report = []
    stress_ran = False
    if (stress_abs or stress_rel) and executed < budget:
        stress_ran = True
        stress_engine = ReferenceGraph(
            stress_columns(columns, stress_abs, stress_rel),
            dates,
            digits,
            budget - executed,
        )
        try:
            stressed = stress_engine.evaluate(plan)[plan["root"]]
            for i, group in enumerate(evaluated):
                for nominal in group if isinstance(group, list) else [group]:
                    if nominal["value"] is None:
                        continue
                    ref = selected(stressed, i, nominal["entity"])
                    state, lo, hi = case_for(nominal["value"], ref, atol, rtol)
                    if state != "PASS":
                        stress_report.append(
                            {
                                "date": nominal["date"],
                                "entity": nominal["entity"],
                                "status": state,
                                "source": "hypothetical_input_perturbation",
                                "reason": ref.reason,
                                "reference": bounds(ref),
                                "error_min": str(lo) if lo is not None else None,
                                "error_max": str(hi) if hi is not None else None,
                            }
                        )
        except ReferenceIssue as exc:
            stress_report.append(
                {
                    "status": exc.state,
                    "reason": exc.reason,
                    "source": "hypothetical_input_perturbation",
                }
            )
        executed += stress_engine.steps
    audit = audit_nodes(candidate, reference, source, digits, atol, rtol)
    rejected = next(
        (
            r
            for r in flatten_rows(evaluated)
            if r["status"] not in {"PASS", *NON_OUTPUT}
        ),
        None,
    )
    passed = any(r["status"] == "PASS" for r in flatten_rows(evaluated))
    return {
        "id": ident,
        "formula": expr,
        "status": rejected["status"]
        if rejected
        else "PASS"
        if passed
        else "UNVERIFIED",
        "certified": passed and rejected is None,
        "reason": rejected["reason"] if rejected else None,
        "values": [
            [r["value"] for r in row] if isinstance(row, list) else row["value"]
            for row in evaluated
        ]
        if rejected is None and passed
        else [],
        "rows": evaluated,
        "graph": plan,
        "audit": audit,
        "precision_stages": stages,
        "stress": stress_report,
        "stress_status": "UNVERIFIED" if stress_report else "PASS" if stress_ran else "NOT_RUN",
        "primitive_trace": engine.primitive_trace,
        "primitive_trace_truncated": engine.trace_truncated,
        "work": executed,
        "executed_at": datetime.now(timezone.utc).isoformat(),
    }, executed


def certified_evaluate_many(
    formulas,
    columns,
    *,
    dates,
    available_at,
    decision_at=None,
    computed_at=None,
    uncertainty=None,
    policy=None,
    mode="strict",
    allowed_windows=None,
):
    """Certify each formula independently. Only accepted cells populate values."""
    if not isinstance(formulas, (list, tuple)):
        return [failed(None, None, "INPUT_ERROR", "formulas must be a list or tuple")]
    if len(formulas) > 128:
        return [
            failed(
                None,
                None,
                "INPUT_ERROR",
                "too many formulas for one certification batch",
            )
        ]
    specs = [
        {"id": f.get("id", i), "expr": f.get("expr")}
        if isinstance(f, Mapping)
        else {"id": i, "expr": f}
        for i, f in enumerate(formulas)
    ]
    if not specs:
        return []
    if mode not in {"strict", "precision"}:
        return [failed(f["id"], f["expr"], "INPUT_ERROR", "expected strict or precision mode") for f in specs]
    try:
        if allowed_windows is not None and (
            not isinstance(allowed_windows, (list, tuple))
            or any(type(w) is not int or w < 1 for w in allowed_windows)
        ):
            raise ReferenceIssue("INPUT_ERROR", "allowed_windows must contain positive integers")
        config = policy if policy is not None else CertificationPolicy()
        limits = tolerance(config)
        completed = timestamp(computed_at) if computed_at is not None else None
        day, deadlines, ref, binary, source, entities = prepare(
            columns,
            dates,
            available_at,
            decision_at,
            uncertainty or {},
            config.max_cells,
        )
        candidates = candidate_batch(specs, binary, day, config, entities, allowed_windows)
    except ReferenceIssue as exc:
        return [failed(f["id"], f["expr"], exc.state, exc.reason) for f in specs]
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        return [
            failed(f["id"], f["expr"], "UNVERIFIED", f"candidate channel failed: {exc}")
            for f in specs
        ]
    results = []
    remaining = config.max_work
    for f, c in zip(specs, candidates, strict=True):
        try:
            result, used = run_formula(
                f, c, day, deadlines, ref, source, config, limits, completed, remaining
            )
        except (ReferenceIssue, ArithmeticError, IndexError, ValueError) as exc:
            result = failed(
                f["id"], f["expr"], getattr(exc, "state", "UNVERIFIED"), str(exc)
            )
            used = 0
        result["mode"] = mode
        if result["status"] == "UNVERIFIED" and any(
            marker in (result.get("reason") or "").lower()
            for marker in ("budget", "timeout", "timed out", "resource limit")
        ):
            result["failure_kind"] = "RESOURCE_LIMIT"
        if mode == "precision":
            # Diagnostic carriers remain separate from publishable values.
            rows = result["rows"]
            def diagnostic(row):
                return None if row["status"] == "LOOKAHEAD_ERROR" else row["candidate"]
            result["candidate_values"] = [
                [diagnostic(cell) for cell in row] if isinstance(row, list) else diagnostic(row)
                for row in rows
            ] if rows else c.get("values", []) if decision_at is None else []
            result["would_certify"] = result["certified"]
            result["certified"], result["values"] = False, []
        results.append(result)
        remaining -= used
    return results


def certified_evaluate_formula(formula, columns, **options):
    """Run a single certified formula with the same policy as batch execution."""
    return certified_evaluate_many([formula], columns, **options)[0]


def inspect_formula_precision(formula, columns, **options):
    return certified_evaluate_formula(formula, columns, **{**options, "mode": "precision"})


def inspect_many_precision(formulas, columns, **options):
    return certified_evaluate_many(formulas, columns, **{**options, "mode": "precision"})


def certification_catalog():
    records = []
    for op in catalog()["operators"]:
        rule = control_for(op["name"])
        module, kernel = ("certification_special.py", "normal_value") if rule in {"iteration", "approximation"} else (
            ("certification_reference.py", "point_op") if op["name"] in POINT else ("certification_series.py", "reference dispatch")
        )
        records.append(
            {
                **op,
                "expansion": rule,
                "offline_reference": {"module": f"oplib/test/offline/{module}", "kernel": kernel},
                "controls": controls_for(op["name"]),
                "time_axis": "per date" if rule == "cross_section" else "by entity",
                "elapsed_dependency": "signed windows through t + maxLag"
                if op["name"].startswith("lead_lag")
                else "tracked from actual reference inputs",
                "independent_reference": bool(rule),
                "interval_propagation": bool(rule),
                "certification": "per_input" if rule else "UNVERIFIED",
                "reason": None
                if rule
                else "No registered independent reference enclosure",
            }
        )
    return records
