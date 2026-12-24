"""Python bridge for quant-oplib (Node.js + mathjs).

All factor computations in Step 4 are executed by the Node engine via this bridge,
so the Python pipeline and generated factor code use exactly one implementation.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .dates import wire_timestamp

__all__ = ["OplibError", "validate_formula", "generate_formula_tree", "evaluate_formula", "evaluate_many", "catalog", "run_payload", "validate_backtest_config", "compile_backtest_config", "run_backtest"]

_PKG_DIR = Path(__file__).resolve().parent
OPLIB_DIR = Path(os.environ.get("QUANT_OPLIB_DIR", _PKG_DIR.parent.parent))
CLI = OPLIB_DIR / "bin" / "quant-opl.mjs"
NODE = os.environ.get("QUANT_OPLIB_NODE", "node")


class OplibError(RuntimeError):
    def __init__(self, code: str, message: str, detail: Any = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.detail = detail


def _run(args: list[str]) -> dict:
    proc = subprocess.run([NODE, str(CLI), *args], capture_output=True, text=True, cwd=str(OPLIB_DIR))
    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        raise OplibError("E_PROCESS", f"quant-opl returned non-JSON: {proc.stdout[:500]} {proc.stderr[:500]}")
    if proc.returncode != 0:
        err = payload.get("error") or {"code": "E_PROCESS", "message": proc.stderr[:500]}
        raise OplibError(err.get("code", "E_PROCESS"), err.get("message", str(err)), err.get("detail"))
    return payload


def catalog() -> dict:
    return _run(["catalog"])


def _allowed_windows(windows):
    if windows is None:
        return None
    windows = list(windows)
    if any(isinstance(w, (bool, np.bool_)) or not isinstance(w, Integral) or not 1 <= w <= 2**53 - 1 for w in windows):
        raise OplibError("E_BAD_ARG", "allowed_windows must contain positive integer window sizes")
    return [int(w) for w in windows]


def validate_formula(expr: str, symbols: Sequence[str], allowed_windows: Sequence[int] | None = None) -> dict:
    args = ["validate", "--formula", expr, "--symbols", ",".join(symbols)]
    if allowed_windows:
        args += ["--windows", ",".join(map(str, _allowed_windows(allowed_windows)))]
    return _run(args)


def generate_formula_tree(expr, symbols=None, *, allow_partial=False, rewrite_stable=True):
    args = ["tree", "--formula", expr]
    if symbols is not None:
        args += ["--symbols", ",".join(symbols)]
    if allow_partial:
        args += ["--allow-partial"]
    if not rewrite_stable:
        args += ["--no-stable-rewrite"]
    return _run(args)


def _clean_value(v):
    if isinstance(v, (list, tuple)):
        return [_clean_value(x) for x in v]
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        raise OplibError("E_BAD_VALUE", "boolean input is outside the numeric DSL")
    if isinstance(v, str):
        return v
    f = float(v)
    if np.isinf(f):
        raise OplibError("E_NONFINITE_INPUT", "infinite input is outside the numeric DSL")
    return None if np.isnan(f) else f


def _to_columns(columns: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in columns.items():
        if isinstance(v, np.ndarray):
            v = v.tolist()
        out[k] = _clean_value(v)
    return out


def _parse_values(res: dict) -> np.ndarray:
    vals = res["values"]
    if vals and isinstance(vals[0], list):
        return np.array([[np.nan if x is None else float(x) for x in row] for row in vals], dtype=float)
    return np.array([np.nan if x is None else float(x) for x in vals], dtype=float)


# ---------------- persistent worker support ----------------
import threading, atexit
_tls = threading.local()
_WORKERS = []
_WORK_LOCK = threading.Lock()

def _start_worker():
    p = subprocess.Popen([NODE, str(OPLIB_DIR / 'bin' / 'quant-opl-worker.mjs')],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1, cwd=str(OPLIB_DIR))
    with _WORK_LOCK:
        _WORKERS.append(p)
    return p

def _get_worker():
    p = getattr(_tls, 'worker', None)
    if p is None or p.poll() is not None:
        p = _start_worker()
        _tls.worker = p
    return p

def _worker_call(request: dict) -> dict:
    p = _get_worker()
    line = json.dumps(request, ensure_ascii=False, allow_nan=False)
    try:
        p.stdin.write(line + '\n')
        p.stdin.flush()
        resp_line = p.stdout.readline()
    except Exception as e:
        raise OplibError('E_WORKER', f'worker write/read failed: {e}')
    if not resp_line:
        err = p.stderr.read() if p.stderr else ''
        raise OplibError('E_WORKER', f'worker terminated without response: {err[:500]}')
    resp = json.loads(resp_line)
    if not resp.get('ok'):
        e = resp.get('error') or {}
        raise OplibError(e.get('code', 'E_WORKER'), e.get('message', ''), e.get('detail'))
    return resp

def _shutdown_workers():
    with _WORK_LOCK:
        for p in list(_WORKERS):
            try:
                if p.poll() is None:
                    p.stdin.close(); p.terminate()
            except Exception:
                pass
        _WORKERS.clear()

atexit.register(_shutdown_workers)

def run_payload(payload: dict) -> dict:
    """Evaluate payload through persistent Node worker (fast path); returns results mapping."""
    formulas = payload.get('formulas')
    if formulas is None:
        formulas = [{'id': 0, 'expr': payload.get('formula')}]
    req = {
        'columns': payload.get('columns', payload.get('data', {})),
        'dates': payload.get('dates'),
        'formulas': formulas,
        'allowedWindows': (payload.get('options') or {}).get('allowedWindows'),
        'includeValues': (payload.get('options') or {}).get('includeValues', True),
        'options': payload.get('options') or {},
    }
    resp = _worker_call(req)
    results = resp['results']
    if payload.get('formula') is not None and payload.get('formulas') is None:
        r = results[0]
        if not r.get('ok'):
            e = r.get('error') or {}
            raise OplibError(e.get('code', 'E_UNKNOWN'), e.get('message', ''), e.get('detail'))
        return r
    out = {'results': results, 'meta': {'count': len(results), 'ok': sum(1 for r in results if r.get('ok')), 'failed': sum(1 for r in results if not r.get('ok'))}}
    return out


def _evaluation_options(columns, allowed_windows, mode, purpose, time_options):
    options = {"symbols": list(columns)}
    if mode is not None:
        options["mode"] = mode
    if purpose is not None:
        options["purpose"] = purpose
    if allowed_windows is not None:
        options["allowedWindows"] = _allowed_windows(allowed_windows)
    wire_options = {"diagnostics": "diagnostics", "include_tree": "includeTree",
                    "include_rewrites": "includeRewrites", "rewrite_stable": "rewriteStable"}
    invalid = set(time_options) - {"available_at", "decision_at", "computed_at"} - wire_options.keys()
    if invalid:
        raise OplibError("E_BAD_ARG", "unsupported evaluation options: " + ", ".join(sorted(invalid)))

    def encode(value):
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return wire_timestamp(value)

    for name, value in time_options.items():
        if name == "available_at" and value is not None:
            options[name] = {key: encode(item) for key, item in value.items()}
        elif name in wire_options:
            options[wire_options[name]] = value
        else:
            options[name] = encode(value)
    return options


def evaluate_formula(expr: str, columns: dict[str, Any], dates: Sequence[str] | None = None,
                     allowed_windows: Sequence[int] | None = None, *, mode=None,
                     purpose=None, **time_options) -> dict:
    options = _evaluation_options(columns, allowed_windows, mode, purpose, time_options)
    payload = {"columns": _to_columns(columns), "formula": expr,
               "dates": [wire_timestamp(d) for d in dates] if dates is not None else None,
               "options": options}
    res = run_payload(payload)
    res["values_array"] = _parse_values(res)
    res["ast"] = res.get("astJson")
    return res


def evaluate_many(formulas: Sequence[Any], columns: dict[str, Any], dates: Sequence[str] | None = None,
                  allowed_windows: Sequence[int] | None = None, include_values: bool = True, *,
                  mode=None, purpose=None, **time_options) -> list[dict]:
    options = _evaluation_options(columns, allowed_windows, mode, purpose, time_options)
    options["includeValues"] = include_values
    fs = [{"id": f.get("id", i), "expr": f["expr"]} if isinstance(f, dict)
          else {"id": i, "expr": f} for i, f in enumerate(formulas)]
    payload = {"columns": _to_columns(columns), "formulas": fs,
               "dates": [wire_timestamp(d) for d in dates] if dates is not None else None,
               "options": options}
    results = run_payload(payload)["results"]
    for r in results:
        if r.get("ok"):
            if "values" in r:
                r["values_array"] = _parse_values(r)
            r["ast"] = r.get("astJson")
        else:
            e = r.get("error", {})
            r["error_obj"] = OplibError(e.get("code", "E_UNKNOWN"), e.get("message", ""), e.get("detail"))
    return results

def evaluate_excel(*args, **kwargs):
    from .excel import evaluate_excel as run_workbook

    return run_workbook(*args, **kwargs)

__all__.append("evaluate_excel")


def validate_backtest_config(config, data=None):
    from .backtest import validate_backtest_config as _validate
    return _validate(config, data)


def compile_backtest_config(config, data=None):
    from .backtest import compile_backtest_config as _compile
    return _compile(config, data)


def run_backtest(config, data=None, options=None):
    from .backtest import run_backtest as _run
    return _run(config, data, options)
