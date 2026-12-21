"""Create a reproducible XLSX certification job and verify its publication gate."""

import argparse
import sys
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "oplib" / "python"))
from quant_oplib.certification_excel import HEADERS, certified_evaluate_excel


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument(
        "directory", type=Path, help="new directory for the demo workbooks and audits"
    )
    path = args.parse_args().directory
    path.mkdir()
    source = path / "input.xlsx"
    workbook = Workbook()
    workbook.active.append(HEADERS)
    for day in ("2025-01-01", "2025-01-02", "2025-01-03"):
        # Store original vendor decimals as text to preserve all digits.
        workbook.active.append([day, "10000000000000000", day + "T08:00:00+00:00"])
    workbook.save(source)
    workbook.close()
    spread = certified_evaluate_excel("(x+1)-x", {"x": source}, path / "certified.xlsx")
    signal = certified_evaluate_excel(
        "threshold((x+1)-x,0.5)", {"x": source}, path / "blocked.xlsx"
    )
    assert spread["published"] and spread["values"] == [1, 1, 1]
    assert signal["status"] == "THRESHOLD_FLIP" and not (path / "blocked.xlsx").exists()
    print(f"Published {path / 'certified.xlsx'}")
    print(f"Blocked signal documented in {path / 'blocked.audit.json'}")


if __name__ == "__main__":
    main()
