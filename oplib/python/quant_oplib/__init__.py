"""Python bridge for quant-oplib (Node.js + mathjs).

All factor computations in Step 4 are executed by the Node engine via this bridge,
so the Python pipeline and generated factor code use exactly one implementation.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["OplibError", "validate_formula", "evaluate_formula", "evaluate_many", "catalog", "run_payload", "run_backtest", "validate_backtest_config"]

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


def validate_formula(expr: str, symbols: Sequence[str], allowed_windows: Sequence[int] | None = None) -> dict:
    args = ["validate", "--formula", expr, "--symbols", ",".join(symbols)]
    if allowed_windows:
        args += ["--windows", ",".join(str(int(w)) for w in allowed_windows)]
    return _run(args)


def _clean_value(v):
    if isinstance(v, list):
        return [_clean_value(x) for x in v]
    if v is None:
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def _to_columns(columns: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in columns.items():
        if isinstance(v, np.ndarray):
            if v.ndim == 2:
                out[k] = [[None if not np.isfinite(x) else float(x) for x in row] for row in v]
            else:
                out[k] = [None if not np.isfinite(x) else float(x) for x in v.tolist()]
        elif isinstance(v, (list, tuple)):
            out[k] = _clean_value(list(v))
        else:
            out[k] = float(v)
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


def evaluate_formula(expr: str, columns: dict[str, Any], dates: Sequence[str] | None = None,
                     allowed_windows: Sequence[int] | None = None) -> dict:
    payload = {"columns": _to_columns(columns), "formula": expr, "dates": list(dates) if dates is not None else None,
               "options": {"symbols": list(columns.keys())}}
    if allowed_windows:
        payload["options"]["allowedWindows"] = [int(w) for w in allowed_windows]
    res = run_payload(payload)
    res["values_array"] = _parse_values(res)
    res["ast"] = res.get("astJson")
    return res


def evaluate_many(formulas: Sequence[Any], columns: dict[str, Any], dates: Sequence[str] | None = None,
                  allowed_windows: Sequence[int] | None = None, include_values: bool = True) -> list[dict]:
    fs = []
    for i, f in enumerate(formulas):
        if isinstance(f, dict):
            fs.append({"id": f.get("id", i), "expr": f["expr"]})
        else:
            fs.append({"id": i, "expr": f})
    payload = {"columns": _to_columns(columns), "formulas": fs, "dates": list(dates) if dates is not None else None,
               "options": {"symbols": list(columns.keys()), "includeValues": include_values}}
    if allowed_windows:
        payload["options"]["allowedWindows"] = [int(w) for w in allowed_windows]
    out = run_payload(payload)
    results = out["results"]
    for r in results:
        if r.get("ok"):
            if "values" in r:
                r["values_array"] = _parse_values(r)
            r["ast"] = r.get("astJson")
        else:
            e = r.get("error", {})
            r["error_obj"] = OplibError(e.get("code", "E_UNKNOWN"), e.get("message", ""), e.get("detail"))
    return results


# Backtest bridge (lazy import to avoid circular dependency at module init)
def run_backtest(config, data=None, options=None):
    from .backtest import run_backtest as _run
    return _run(config, data, options)


def validate_backtest_config(config):
    from .backtest import validate_backtest_config as _validate
    return _validate(config)
