# quant-oplib

Numerically stable financial operators and a formula engine powered by the math.js parser.

- 235 registered operators with shared definitions, argument validation, observation-based windows, and explicit missing-value rules.
- Structured formula trees for all 235 registered operators, with control nodes for sorting, indexing, matrix operations, and recurrence.
- Point-in-time evaluation with row and panel availability, month-end calendar alignment, and delayed availability for signed lead-lag searches.
- Python and Excel evaluation through the Node worker.
- Unified backtest module: fixed definition library, executable AST templates, deterministic AST engine over subject operator kernels/stats/dates, schema field mapping and generated handbook.

## Install and verify

```bash
npm ci
python -m pip install -r ../requirements.txt
bash test/run_all.sh
```

Install `requirements-native.txt` in a development environment to compare the optional Numba backend using `python test/native_parity.py`.

## Quick use

```bash
node bin/quant-opl.mjs validate --formula 'ts_mean(close,20)' --symbols close
node bin/quant-opl.mjs tree --formula 'ts_mean(close,20)' --symbols close --text
node bin/quant-opl.mjs rewrite-rules --pretty
node bin/quant-opl.mjs eval --input evaluation.json
node bin/quant-opl.mjs excel --input workbook_job.json
node bin/quant-opl.mjs backtest --input ../examples/backtest_sample.json
```

```python
import sys
sys.path.insert(0, 'python')
from quant_oplib import evaluate_formula

result = evaluate_formula('ts_mean(close,2)', {'close': [2., 3., 5.]})
print(result['values_array'])
```

For factor/formula backtests pass `purpose='backtest'`, `dates`, `available_at`, and `decision_at`. For unified backtest evaluation call `run_backtest(config, data)` (see `../docs/11_回测模块源码审查与设计.md` and `../docs/12_回测模块算子手册.md`). Excel exports retain date, value, and availability timestamp. The accompanying JSON includes per-row status and the formula tree. See the [API](../docs/02_算子库架构与API.md) and [operator handbook](../docs/03_算子手册.md).
