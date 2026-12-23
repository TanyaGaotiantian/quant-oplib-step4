#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
node test/edge_cases.mjs
node test/causality.mjs
node test/formula_tree_eval.mjs
node test/backtest_definitions.mjs
node test/backtest_metrics.mjs
node test/backtest_sim.mjs
python3 test/oracle_core.py
python3 test/oracle_technical.py
python3 test/oracle_panel.py
python3 test/precision_cases.py
python3 test/precision_certification.py
echo "ALL OPLIB TESTS PASSED"
