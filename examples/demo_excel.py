"""Create a three-column input and evaluate it at per-row decision times."""

import argparse
import sys
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oplib" / "python"))
from quant_oplib import evaluate_excel
from quant_oplib.excel import HEADERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for the workbooks")
    path = parser.parse_args().directory
    path.mkdir()
    source = path / "input.xlsx"
    days = ["2024-06-03", "2024-06-04", "2024-06-05"]
    workbook = Workbook()
    workbook.active.append(HEADERS)
    for day, value in zip(days, [10.0, 11.0, 12.0], strict=True):
        workbook.active.append([day, value, day + "T08:00:00Z"])
    workbook.save(source)
    workbook.close()
    decision_at = [f"{day}T{hour}:00:00Z" for day, hour in zip(days, ["09", "07", "09"], strict=True)]
    result = evaluate_excel("ts_mean(x,2)", {"x": source}, path / "factor.xlsx",
                            purpose="backtest", decision_at=decision_at)
    assert result["published"] and result["values"] == [None, None, 11.5]
    print(path / "factor.xlsx")
    print(path / "factor.audit.json")


if __name__ == "__main__":
    main()
