# quant-oplib

Financial time-series operator library and AST formula engine built on **mathjs 15.3.0**.

- 235 registered operators: base 39, time_series 90, cross_section 25, distribution 10, scale 9, combine 4, technical 58.
- Safe DSL: mathjs `parse` AST whitelist, operator registry validation, window/lag parameter checks.
- Observation-based trailing windows, month-end calendar alignment, and explicit availability checks for signed lead-lag in backtests.
- Panel support: 1D `[T]` or 2D `[T][N]`; time-series ops column-wise, cross-section ops row-wise.
- Python bridge (`python/quant_oplib`) calls a persistent Node worker; CLI: `bin/quant-opl.mjs`.
- Independent Python reference, auditable structural expansion, and research, precision-inspection and strict-publication modes.

## Install
```bash
npm ci
# Python bridge and tests: python -m pip install -r ../requirements.txt
# Optional native parity environment: python -m pip install -r requirements-native.txt
```

## Verify
```bash
node bin/quant-opl.mjs version
node bin/quant-opl.mjs catalog --pretty | head -40
bash test/run_all.sh
python test/native_parity.py
```

## Quick use
```bash
node bin/quant-opl.mjs validate --formula "ts_zscore(sma(close,20),60)" --symbols close --windows 5,10,20,60
```
```python
import sys; sys.path.insert(0, 'python')
import quant_oplib as qlop
res = qlop.evaluate_formula('ts_zscore(sma(close,20),60)', {'close': [...]}, allowed_windows=[5,10,20,60])
print(res['values_array'])
```

See the [API](../docs/02_算子库架构与API.md), [operator handbook](../docs/03_算子手册.md), and [acceptance report](../docs/11_算子库整改验收报告.md).
