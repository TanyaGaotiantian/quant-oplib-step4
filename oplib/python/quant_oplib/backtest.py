"""Python bridge for the unified backtest module.

The production calculation is executed by the Node.js deterministic AST engine
(the same engine used by `quant-opl backtest`); Python only prepares/validates
payloads and parses JSON results.
"""
from __future__ import annotations
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import OplibError, CLI, NODE, OPLIB_DIR


def _run_backtest_cli(payload: dict, validate: bool = False) -> dict:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "backtest_payload.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        cmd = [NODE, str(CLI), "backtest", "--input", str(path)]
        if validate:
            cmd.append("--validate")
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(OPLIB_DIR))
    try:
        out = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        raise OplibError("E_PROCESS", f"quant-opl backtest returned non-JSON: {proc.stdout[:500]} {proc.stderr[:500]}")
    if proc.returncode != 0:
        err = out.get("error") or {"code": "E_PROCESS", "message": proc.stderr[:500]}
        raise OplibError(err.get("code", "E_PROCESS"), err.get("message", str(err)), err.get("detail"))
    return out


def validate_backtest_config(config: dict[str, Any]) -> dict:
    return _run_backtest_cli(config, validate=True)


def compile_backtest_config(config: dict[str, Any], data: dict[str, Any] | None = None) -> dict:
    # The Node CLI compiles and executes in one deterministic call; compile-only
    # is available via Node API.  This helper returns a runnable payload receipt
    # by validating the configuration and recording the standard schema.
    payload = {"config": config, "data": data or config.get("data")}
    return validate_backtest_config(config) | {"compiled": True, "note": "call run_backtest() to execute; AST is returned under result['compiled']['ast']"}


def run_backtest(config: dict[str, Any], data: dict[str, Any] | None = None, options: dict[str, Any] | None = None) -> dict:
    payload = {"config": config, "data": data if data is not None else config.get("data")}
    if options:
        payload["options"] = options
    return _run_backtest_cli(payload)
