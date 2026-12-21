#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
node test/edge_cases.mjs
node test/causality.mjs
python3 test/oracle_core.py
python3 test/oracle_technical.py
python3 test/oracle_panel.py
python3 test/precision_cases.py
python3 test/certification_cases.py
echo "ALL OPLIB TESTS PASSED"
