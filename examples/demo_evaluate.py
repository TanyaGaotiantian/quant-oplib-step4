#!/usr/bin/env python3
"""Minimal demo: evaluate a formula through quant-oplib (Node/mathjs)."""
import math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'oplib' / 'python'))
import quant_oplib as qlop

n = 300
close = [100 + 5 * math.sin(i / 10) + 0.03 * i for i in range(n)]
vol = [1000 + (i * 37) % 400 for i in range(n)]
res = qlop.evaluate_formula(
    'ts_zscore(sma(close, 20), 60)',
    {'close': close, 'volume': vol},
    allowed_windows=[5, 10, 20, 30, 50, 60, 100, 120, 200, 252],
)
print('formula:', 'ts_zscore(sma(close, 20), 60)')
print('operators:', res['functions'])
print('last 5 values:', res['values_array'][-5:])
