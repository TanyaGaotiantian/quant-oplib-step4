# quant-oplib

Financial time-series operator library and AST formula engine built on **mathjs 15.3.0**.

- 235 registered operators: base 39, time_series 90, cross_section 25, distribution 10, scale 9, combine 4, technical 58.
- Safe DSL: mathjs `parse` AST whitelist, operator registry validation, window/lag parameter checks.
- Strict causal semantics: trailing windows only, NaN propagation, domain errors return NaN, no ±Inf.
- Panel support: 1D `[T]` or 2D `[T][N]`; time-series ops column-wise, cross-section ops row-wise.
- Python bridge (`python/quant_oplib`) calls a persistent Node worker; CLI: `bin/quant-opl.mjs`.
- Independent Python Oracle, boundary, causality and operator-coverage tests.

## Install
```bash
npm ci
# Python deps for bridge/tests: pip install -r ../requirements.txt
```

## Verify
```bash
node bin/quant-opl.mjs version
node bin/quant-opl.mjs catalog --pretty | head -40
bash test/run_all.sh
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

Full documentation: `../docs/02_算子库架构与API.md`, `../docs/03_算子手册.md`.
