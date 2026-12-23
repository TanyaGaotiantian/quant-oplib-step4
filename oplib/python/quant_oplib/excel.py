"""Read and write three-column factor workbooks with point-in-time results."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from openpyxl import Workbook, load_workbook

from . import OplibError, evaluate_formula
from .dates import timestamp, wire_timestamp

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
            available.append(wire_timestamp(ready))
    finally:
        book.close()
    return dates, values, available



def _store_binary64(staged, rendered, rows):
    """Serialize the computed Python float with a round-trippable decimal lexeme."""
    sheet_path = "xl/worksheets/sheet1.xml"
    with ZipFile(staged) as source, ZipFile(rendered, "w") as target:
        for entry in source.infolist():
            data = source.read(entry)
            if entry.filename == sheet_path:
                root = ElementTree.fromstring(data)
                for cell in root.iter(NS + "c"):
                    address = cell.get("r", "")
                    stored = cell.find(NS + "v")
                    if stored is not None and address.startswith("B") and address[1:].isdigit():
                        value = rows[int(address[1:]) - 2]["value"]
                        stored.text = repr(value)
                data = ElementTree.tostring(root, encoding="utf-8")
            target.writestr(entry, data)


def evaluate_excel(formula, files, output, *, audit=None, sheet_names=None,
                   text_storage=False, decision_at=None, computed_at=None,
                   allowed_windows=None, purpose=None):
    """Compute and export. A late row stays blank even if its value is known now."""
    if not files:
        raise ValueError("at least one input workbook is required")
    output = Path(output)
    audit = Path(audit) if audit is not None else output.with_suffix(".audit.json")
    if output.suffix.lower() != ".xlsx" or audit.resolve() == output.resolve():
        raise ValueError("choose distinct .xlsx output and audit paths")
    if output.exists() or audit.exists():
        raise FileExistsError("Excel output or audit path already exists")
    columns, available, dates = {}, {}, None
    for name, path in files.items():
        axis, values, times = read_excel_column(path, (sheet_names or {}).get(name), allow_unavailable=True)
        if dates is not None and dates != axis:
            raise ValueError("input Excel date axes differ")
        dates = axis
        columns[name], available[name] = values, times
    result = evaluate_formula(
        formula, columns, dates, allowed_windows, purpose=purpose, available_at=available,
        decision_at=decision_at, computed_at=computed_at, include_tree=True, include_rewrites=True,
    )
    result.pop("values_array", None)
    if any(isinstance(row, list) for row in result["rows"]):
        raise OplibError("E_BAD_OUTPUT", "three-column Excel export requires one result per date")
    with TemporaryDirectory(dir=output.parent) as temp, TemporaryDirectory(dir=audit.parent) as audit_temp:
        staged, rendered = (Path(temp) / name for name in ("openpyxl.xlsx", "rendered.xlsx"))
        book = Workbook()
        try:
            sheet = book.active
            sheet.title = "因子结果"
            sheet.append(HEADERS)
            for row in result["rows"]:
                value = row["value"]
                sheet.append([row["date"], repr(value) if text_storage and value is not None else value,
                              row["available_at"]])
            book.save(staged)
        finally:
            book.close()
        if not text_storage:
            _store_binary64(staged, rendered, result["rows"])
            staged = rendered
        result.update(published=True, storage="decimal_text" if text_storage else "xlsx_numeric")
        staged_audit = Path(audit_temp) / "audit.json"
        staged_audit.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.link(staged, output)
        try:
            os.link(staged_audit, audit)
        except OSError:
            if output.exists() and os.path.samestat(staged.stat(), output.stat()):
                output.unlink()
            raise
    return result
