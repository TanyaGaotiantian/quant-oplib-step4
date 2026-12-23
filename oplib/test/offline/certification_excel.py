"""Three-column XLSX input and fail-closed certified export."""

import json
import os
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from openpyxl import Workbook, load_workbook

from .certification import (
    CertificationPolicy,
    case_for,
    certified_evaluate_formula,
    tolerance,
)
from .certification_inputs import decimal_fraction, timestamp
from .certification_reference import Cell, Interval

HEADERS = ("日期", "数据", "可得时点")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_excel_column(path, sheet_name=None, *, allow_unavailable=False):
    book = load_workbook(path, read_only=True, data_only=False)
    dates, values, available = [], [], []
    try:
        sheet = book[sheet_name] if sheet_name is not None else book.active
        with ZipFile(path) as archive, archive.open(sheet._worksheet_path) as xml:
            stored = {}
            for _, el in ElementTree.iterparse(xml, events=("end",)):
                if el.tag == NS + "c":
                    position = el.get("r", "")
                    if position.startswith("B") and position[1:].isdigit():
                        if el.find(NS + "f") is not None:
                            raise ValueError(
                                "数据列必须保存原始值，不能包含 Excel 公式"
                            )
                        v = el.findtext(NS + "v")
                        if (el.get("t") in {None, "n"}) and v is not None:
                            stored[int(position[1:])] = v
                    el.clear()
                elif el.tag == NS + "row":
                    el.clear()
        entries = iter(sheet.iter_rows(max_col=3, values_only=True))
        if tuple(next(entries, ())) != HEADERS:
            raise ValueError("Excel 表头必须为 日期、数据、可得时点")
        blank = False
        for i, (day, value, ready) in enumerate(entries, start=2):
            if day is None and value is None and ready is None:
                blank = True
                continue
            if (
                blank
                or day is None
                or (ready is None and not (allow_unavailable and value is None))
            ):
                raise ValueError(f"Excel 第 {i} 行缺日期、可得时点或存在空行")
            if value is not None and i not in stored and not isinstance(value, str):
                raise ValueError(f"Excel 第 {i} 行数据不是原始数值或十进制文本")
            dates.append(timestamp(day).date().isoformat())
            values.append(stored.get(i, value))
            available.append(timestamp(ready) if ready is not None else None)
    finally:
        book.close()
    return dates, values, available


def _fail(result, state, reason, audit_path):
    result.update(
        status=state, certified=False, reason=reason, published=False, values=[]
    )
    _write_audit(result, audit_path)
    return result


def _write_audit(result, path):
    with path.open("x", encoding="utf-8") as target:
        json.dump(
            result, target, ensure_ascii=False, indent=2, allow_nan=False, default=str
        )
        target.write("\n")


def certified_evaluate_excel(
    formula,
    files,
    output,
    *,
    audit=None,
    sheet_names=None,
    text_storage=False,
    thresholds=(),
    decision_at=None,
    computed_at=None,
    uncertainty=None,
    policy=None,
    allowed_windows=None,
):
    """Read named Excel columns, certify, write to a staging file and recheck."""
    output = Path(output)
    audit = Path(audit) if audit is not None else output.with_suffix(".audit.json")
    if output.suffix.lower() != ".xlsx" or audit.resolve() == output.resolve():
        raise ValueError("choose distinct .xlsx output and audit paths")
    if output.exists() or audit.exists():
        raise FileExistsError("Excel output or audit path already exists")
    columns, available = {}, {}
    dates = None
    for name, path in files.items():
        axis, values, times = read_excel_column(path, (sheet_names or {}).get(name))
        if dates is None:
            dates = axis
        elif dates != axis:
            raise ValueError("input Excel date axes differ")
        columns[name], available[name] = values, times
    config = policy or CertificationPolicy()
    result = certified_evaluate_formula(
        formula,
        columns,
        dates=dates,
        available_at=available,
        decision_at=decision_at,
        computed_at=computed_at,
        uncertainty=uncertainty,
        policy=config,
        allowed_windows=allowed_windows,
    )
    if not result["certified"]:
        return _fail(
            result,
            result["status"],
            result.get("reason") or "formula is not eligible for publication",
            audit,
        )
    if any(isinstance(row, list) for row in result["rows"]):
        return _fail(
            result,
            "INPUT_ERROR",
            "three-column Excel export requires one result per date",
            audit,
        )
    atol, rtol, *_ = tolerance(config)
    checks = []
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "result.xlsx"
        book = Workbook()
        sheet = book.active
        sheet.title = "认证结果"
        sheet.append(HEADERS)
        for row in result["rows"]:
            ready = row["available_at"]
            when = ready
            value = row["value"]
            sheet.append(
                [
                    row["date"],
                    str(value) if text_storage and value is not None else value,
                    when,
                ]
            )
        book.save(staged)
        book.close()
        check_axis, readback, check_times = read_excel_column(
            staged, allow_unavailable=True
        )
        if check_axis != dates:
            return _fail(result, "INPUT_ERROR", "Excel date round-trip differed", audit)
        for row, value, delivery_time in zip(
            result["rows"], readback, check_times, strict=True
        ):
            expected_time = (
                timestamp(row["available_at"])
                if row["available_at"] is not None
                else None
            )
            if delivery_time != expected_time:
                return _fail(
                    result,
                    "INPUT_ERROR",
                    "Excel availability round-trip differed",
                    audit,
                )
            if row["value"] is None:
                if value is not None:
                    return _fail(
                        result,
                        "PRECISION_FAIL",
                        "Excel changed a missing result",
                        audit,
                    )
                continue
            if value is None:
                return _fail(
                    result, "PRECISION_FAIL", "Excel lost a numeric result", audit
                )
            ref = Interval(*(Fraction(v) for v in row["reference"]))
            raw = decimal_fraction(value)
            status, _, _ = case_for(
                float(raw), Cell(ref, discrete=row["discrete"]), atol, rtol
            )
            for rule in thresholds:
                boundary = decimal_fraction(rule)
                if ref.lower > boundary:
                    expected = True
                elif ref.upper <= boundary:
                    expected = False
                else:
                    status = "THRESHOLD_UNCERTAIN"
                    break
                delivered = raw if text_storage else Fraction.from_float(float(raw))
                if (raw > boundary) != expected or (delivered > boundary) != expected:
                    status = "THRESHOLD_FLIP"
                    break
            checks.append({"date": row["date"], "stored": value, "status": status})
            if status != "PASS":
                result["excel_readback"] = checks
                return _fail(
                    result,
                    status,
                    "Excel round-trip did not preserve numeric or signal certification",
                    audit,
                )
        result.update(
            published=True,
            storage="decimal_text" if text_storage else "xlsx_numeric",
            excel_readback=checks,
        )
        try:
            os.link(staged, output)
            _write_audit(result, audit)
        except OSError:
            # The staged file uses the same filesystem as the output. Remove a
            # publication created by this transaction if its audit cannot be created.
            if output.exists() and os.path.samestat(staged.stat(), output.stat()):
                output.unlink()
            raise
    return result
