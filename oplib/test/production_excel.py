"""Exercise production Python and CLI workbook paths with delayed data."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook, load_workbook

OPLIB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPLIB / "python"))
from quant_oplib import evaluate_excel
from quant_oplib.excel import HEADERS


def write_column(path, dates, values, availability):
    book = Workbook()
    book.active.append(HEADERS)
    for row in zip(dates, values, availability, strict=True):
        book.active.append(row)
    book.save(path)
    book.close()


def workbook_rows(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(book.active.values)
    finally:
        book.close()


def run_excel(request):
    return subprocess.run(["node", str(OPLIB / "bin" / "quant-opl.mjs"), "excel"],
                          input=json.dumps(request), text=True, capture_output=True)


with TemporaryDirectory() as directory:
    base = Path(directory)
    dates = [f"2024-01-{d:02d}" for d in (2, 3, 5, 8, 9, 11)]
    cutoffs = [f"{d}T08:00:00.000000001Z" for d in dates]
    first, second = base / "x.xlsx", base / "y.xlsx"
    write_column(first, dates, [1, 2, 4, 3, 5, 4], dates)
    write_column(second, dates, [3, 1, 2, 4, 3, 5], ["2024-01-02"] * 6)
    files = {"x": str(first), "y": str(second)}
    result_path = base / "lead.xlsx"
    result = evaluate_excel("nan_to_num(lead_lag_best_lag(x,y,3,1),0)", files,
                            result_path, purpose="backtest", decision_at=cutoffs)
    workbook = workbook_rows(result_path)
    assert workbook[0] == HEADERS
    assert result["published"]
    assert result["expansion"]["complete"]
    assert result["rows"][3]["status"] == "LOOKAHEAD_ERROR"
    assert workbook[4] == (dates[3], None, dates[4] + "T00:00:00+00:00")
    assert result["rows"][-1]["status"] == "AWAITING_DATA"
    assert workbook[-1] == (dates[-1], None, None)
    audit = json.loads(result_path.with_suffix(".audit.json").read_text())
    assert audit["values"] == [row[1] for row in workbook[1:]]
    assert not {"certified", "reference", "stress"} & audit.keys()

    late = [f"{d}T08:00:00.000000002Z" for d in dates]
    write_column(second, dates, [99] * 6, late)
    result_path = base / "branch.xlsx"
    request = dict(formula="if(x<2,y,x)", files=files, output=str(result_path),
                   purpose="backtest", decision_at=cutoffs)
    completed = run_excel(request)
    completed.check_returncode()
    result = json.loads(completed.stdout)
    workbook = workbook_rows(result_path)
    assert result["values"] == [None, 2, 4, 3, 5, 4]
    assert workbook[1] == (dates[0], None, dates[0] + "T08:00:00.000000002+00:00")
    assert workbook[2][1] == 2

    rejected_path = base / "invalid.xlsx"
    invalid = run_excel({**request, "formula": "ema(x,0)", "output": str(rejected_path)})
    assert invalid.returncode != 0 and not rejected_path.exists()

print("Production Excel and CLI checks passed")
