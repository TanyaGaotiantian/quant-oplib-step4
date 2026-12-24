#!/usr/bin/env python3
"""Python bridge test for unified backtest module (production calc stays in Node)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "oplib" / "python"))
import quant_oplib as q


def main():
    payload = json.loads((ROOT / "examples" / "backtest_sample.json").read_text(encoding="utf-8"))
    res = q.run_backtest(payload["config"], payload["data"])
    assert res["ok"] and res["N"] == 9
    assert abs(res["metrics"]["sharpe_ratio"]["value"] - 12.353297203423244) < 1e-9
    assert res["metrics"]["open_count"]["value"] == 4
    assert abs(res["metrics"]["excess_return"]["value"] - 0.027996738312830116) < 1e-12
    assert abs(res["metrics"]["max_drawdown"]["value"] - 0.0005) < 1e-12
    assert res["certification"]["passed"] is True
    assert res["productionReady"] is False and res["unresolvedConfirmations"]
    v = q.validate_backtest_config(payload["config"], payload["data"])
    assert v["ok"] and len(v["metricIds"]) == 16 and v["requiredConfirmationIds"]
    c = q.compile_backtest_config(payload["config"], payload["data"])
    assert c["compiledAst"]["schemaVersion"] == "1.0.0" and len(c["astHash"]) == 64
    # Existing factor interface remains unchanged
    old = q.evaluate_formula("sma(x, 3)", {"x": [1, 2, 3, 4, 5]})
    assert old["values_array"][-1] == 4.0
    print("backtest_python_bridge: PASS")


if __name__ == "__main__":
    main()
