#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
node test/edge_cases.mjs
node test/causality.mjs
node test/architecture.mjs
node test/structured_controls.mjs
node test/stable_rewrites.mjs
node test/sync_operator_docs.mjs --check
python3 test/oracle_core.py
python3 test/oracle_technical.py
python3 test/oracle_panel.py
python3 test/precision_cases.py
python3 test/certification_cases.py
python3 test/production_excel.py
echo "ALL OPLIB TESTS PASSED"
