import math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'oplib' / 'python'))
from quant_oplib.mature_branch4 import evaluate_formula

def close(a, b, tol=1e-9):
    if b is None:
        return a is None or (isinstance(a, float) and math.isnan(a))
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return False
    return abs(a - b) <= tol * max(1, abs(b))

# 1) pointwise + lag + threshold
r = evaluate_formula('threshold(diff(x, 1), 0)', {'x': [10, 12, 11, 15, 14]})
assert r['engine'] == 'mature-numpy-pandas-scipy'
v = r['values_array']
assert math.isnan(v[0]) and v[1:] == [1.0, 0.0, 1.0, 0.0]

# 2) time primitives: rolling sum/mean, var, quantile, rank, cov, ema
x = [10, 12, 11, 15, 14]
y = [1, 2, 3, 4, 5]
v = evaluate_formula('sma(x, 3)', {'x': x})['values_array']
assert math.isnan(v[0]) and math.isnan(v[1])
assert close(v[2], 11.0) and close(v[3], 38 / 3) and close(v[4], 40 / 3)

v = evaluate_formula('ts_median(x, 3)', {'x': x})['values_array']
assert math.isnan(v[0]) and math.isnan(v[1]) and close(v[2], 11) and close(v[3], 12) and close(v[4], 14)

v = evaluate_formula('ts_rank(x, 3)', {'x': x})['values_array']
assert close(v[2], 0.5) and close(v[3], 5 / 6) and close(v[4], 0.5)

v = evaluate_formula('rolling_cov(x, y, 3)', {'x': x, 'y': y})['values_array']
assert close(v[2], 0.5, tol=1e-9) and close(v[3], 1.5) and close(v[4], 1.5)

v = evaluate_formula('ema(x, 3)', {'x': x})['values_array']
assert math.isnan(v[0]) and math.isnan(v[1]) and close(v[2], 11) and close(v[3], 13) and close(v[4], 13.5)

# 3) pointwise more: log1p, sqrt, pow, round, isnan, if/<
v = evaluate_formula('log1p(x)', {'x': [1e-12, 0.1, 9.0]})['values_array']
assert close(v[0], 1e-12, tol=1e-12)
v = evaluate_formula('round(x, 2)', {'x': [2.345, -2.345, 1.005]})['values_array']
assert close(v[0], 2.35) and close(v[1], -2.35) and close(v[2], 1.01)
v = evaluate_formula('isnan(x)', {'x': [1.0, None, -2.0]})['values_array']
assert v == [0.0, 1.0, 0.0]
v = evaluate_formula('if(x > 0, x, 0 - x)', {'x': [-2, 0, 3]})['values_array']
assert v == [2.0, 0.0, 3.0]

# 4) calendar lag via pandas DateOffset + searchsorted
v = evaluate_formula('cal_lag(x, 1)', {'x': [10, 20, 30, 40]},
                     dates=['2024-01-31', '2024-02-29', '2024-03-31', '2024-04-30'])['values_array']
assert math.isnan(v[0]) and math.isnan(v[1]) and close(v[2], 20) and close(v[3], 20)

# 5) mature control rules: direction consistency, RSI, MACD, probit
series = [1, 2, 3, 2, 4, 3, 5, 6, 4, 7, 8, 9, 10, 11, 9, 12, 13, 14, 15, 14]
r = evaluate_formula('ts_cv(log1p(ts_zscore(ts_direction_consistency(x, 5), 5)), 5)', {'x': series})
assert r['engine'] == 'mature-numpy-pandas-scipy'
assert any(isinstance(a, float) and math.isfinite(a) for a in r['values_array'])
r = evaluate_formula('rsi(x, 5)', {'x': series})
assert r['engine'] == 'mature-numpy-pandas-scipy'
r = evaluate_formula('macd_line(x, 3, 6)', {'x': series})
assert r['engine'] == 'mature-numpy-pandas-scipy'
v = evaluate_formula('probit(x)', {'x': [0.5, 0.975]})['values_array']
assert close(v[0], 0.0) and close(v[1], 1.959963984540054, tol=1e-9)

# 6) unsupported control rule falls back transparently and marks engine
m = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
r = evaluate_formula('cs_mean(x)', {'x': m})
assert r['engine'] == 'oplib_fallback'
assert close(r['values_array'][0], 2.0) and close(r['values_array'][1], 5.0) and close(r['values_array'][2], 8.0)
print('branch4_mature_engine: PASS')
