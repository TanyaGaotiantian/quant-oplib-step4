#!/usr/bin/env python3
"""Cross-check Numba native backend option formulas against Node quant-oplib."""
import json
import sys
import argparse
import importlib.util
import re
from datetime import date
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT.parent / 'pipeline' / 'scripts'))
import quant_oplib as q
from quant_oplib import native_backend as NB
from quant_oplib.dates import calendar_lag_indices
from quant_oplib.native_engine import WINDOWS

# These traversal option expressions are the public DSL equivalents of the
# numeric dispatch codes in native_backend.py. An external traversal module,
# when present, exercises its own option constructors as well.
STANDALONE = {
    "B01": "x",
    "B02": "diff(x, 1)",
    "B03": "pct_change(x, {w})",
    "B04": "cal_pct_change(x, 12)",
    "B05": "diff2(x, 1)",
    "B06": "ts_slope(x, {w})",
    "B07": "ts_r2(x, {w})",
    "B08": "ts_direction_consistency(x, {w})",
    "B09": "ts_streak(x, {w})",
    "B10": "ts_up_ratio(x, {w})",
    "B11": "delay(x, {w})",
    "B12": "ema_halflife(x, {half})",
    "B13": "sma(x, {w})",
    "B14": "ema(x, {w})",
    "B15": "wma(x, {w})",
    "B16": "ma_diff(x, 5, {w})",
    "B17": "ts_cycle(x, {w})",
    "B18": "ts_seasonal_adjust(x, {w})",
    "B19": "ts_kalman(x, {alpha}, 1)",
    "B20": "ts_highpass(x, {w})",
    "C01": "ts_rank(x, {w})",
    "C02": "ts_zscore(x, {w})",
    "C03": "ts_range_position(x, {w})",
    "C04": "ts_dist_high_pct(x, {w})",
    "C05": "ts_deviation_pct(x, {w})",
    "C06": "cal_diff(x, 12)",
    "C07": "ts_residual(x, {w})",
    "C08": "x",
    "D01": "x",
    "D02": "ts_minmax(x, {w})",
    "D03": "log1p(x)",
    "D04": "sign_amplitude(x, 0.5)",
    "D05": "signed_log(x)",
    "D06": "winsorize_ts(x, 0.05, 0.95, {w})",
    "D07": "clip(x, -3, 3)",
    "D08": "ts_robust_z(x, {w})",
    "D09": "ts_rank(x, {w})",
    "D10": "ts_rank(x, {w})",
    "D11": "ts_normal_score(x, {w})",
    "D12": "ts_bin(x, {w}, 4)",
    "E01": "ts_mean(x, {w})",
    "E02": "ts_std(x, {w})",
    "E03": "ts_cv(x, {w})",
    "E04": "(ts_upside_std(x, {w}) - ts_downside_std(x, {w}))",
    "E05": "ts_skew(x, {w})",
    "E06": "ts_kurt(x, {w})",
    "E07": "ts_tail_contrib(x, {w}, 0.1)",
    "E08": "safe_div(ts_mean(x, {w}), ts_std(x, {w}))",
    "F01": "x",
    "F02": "safe_div(x, ref)",
    "F03": "(x - ref)",
    "F04": "(x * ref)",
    "F05": "weighted_sum(x, 0.5, ref, 0.5)",
    "F06": "pca_score({w}, x, ref)",
    "F07": "ifelse(close > sma(close, 200), x, 0)",
    "F08": "tanh(x)",
    "F09": "ifelse(x > 0, x, -0.5 * x)",
    "F10": "safe_div(x, 1 + abs(x))",
    "F11": "threshold(x, 0)",
    "F12": "sign(x)",
}
T = None
if importlib.util.find_spec('traversal') is not None:
    import traversal as T


def options_for(dim, window):
    if T is not None:
        return [(o['id'], o['fn']('x', window, 'ref', 'macro')) for o in getattr(T, dim + '_OPTIONS')]
    return [(name, expr.format(w=window, half=window / 2, alpha=f'{2/(window+1):.6g}'))
            for name, expr in STANDALONE.items() if name.startswith(dim)]


def cal_lag_index(dates, months=12):
    indices = calendar_lag_indices([date.fromisoformat(d) for d in dates], months)
    return np.array([-1 if i is None else i for i in indices], dtype=np.int64)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(20261220)
    Tn = 420
    # use real-like dates
    import pandas as pd
    dates = pd.bdate_range('2024-01-01', periods=Tn).strftime('%Y-%m-%d').tolist()
    x = rng.normal(0, 1, Tn) + np.linspace(0, 2, Tn)
    # add NaNs leading/occasional
    x[:5] = np.nan
    x[100] = np.nan
    ref = rng.normal(0, 1, Tn); ref[:3] = np.nan
    close = rng.normal(100, 2, Tn); close[:2] = np.nan
    x = x.astype(np.float64); ref = ref.astype(np.float64); close = close.astype(np.float64)
    dates_list = list(dates)
    cal_idx = cal_lag_index(dates, 12)
    # Node mask for F07: close > sma(close,200) strict
    # use node formula to get mask
    mask_res = q.run_payload({'dates':dates_list,'columns':{'close':q._to_columns({'close':close})['close']},
        'formulas':[{'id':0,'expr':'close > sma(close, 200)'}], 'options':{'allowedWindows':list(map(int, WINDOWS))}})
    mask = np.array([np.nan if v is None else float(v) for v in mask_res['results'][0]['values']])
    # collect all option formulas (B/C/D/E/F) for every window; D only w uses; all include 10 windows
    formulas=[]; meta=[]
    def add(dim, oid, expr, func):
        formulas.append({'id':len(formulas),'expr':expr}); meta.append((dim,oid,expr,func))
    for k in map(int, WINDOWS):
        for oid, expr in options_for('B', k):
            add('B', oid, expr, lambda c=int(oid[1:]), k=k: NB.apply_B(c, x, k, cal_idx))
        for oid, expr in options_for('C', k):
            add('C', oid, expr, lambda c=int(oid[1:]), k=k: NB.apply_C(c, x, k, cal_idx))
        for oid, expr in options_for('D', k):
            add('D', oid, expr, lambda c=int(oid[1:]), k=k: NB.apply_D(c, x, k))
        for oid, expr in options_for('E', k):
            add('E', oid, expr, lambda c=int(oid[1:]), k=k: NB.apply_E(c, x, k))
        for oid, expr in options_for('F', k):
            add('F', oid, expr, lambda c=int(oid[1:]), k=k: NB.apply_F(c, x, k, ref, mask))
    cols=q._to_columns({'x':x,'ref':ref,'close':close,'open':close,'high':close,'low':close,'volume':close,'oi':close})
    # evaluate in batches
    res_map={}
    B=80
    for i in range(0,len(formulas),B):
        sub=formulas[i:i+B]
        rr=q.run_payload({'dates':dates_list,'columns':cols,'formulas':sub,'options':{'allowedWindows':list(map(int, WINDOWS)),'includeValues':True}})
        for r in rr['results']: res_map[r['id']]=r
    fails=[]; maxerr=0.0
    for i,(f,(dim,oid,expr,func)) in enumerate(zip(formulas,meta)):
        r=res_map.get(i)
        if not r or not r.get('ok'):
            fails.append((dim,oid,expr,'NODE_ERR',r.get('error') if r else None)); continue
        node=np.array([np.nan if v is None else float(v) for v in r['values']],float)
        try:
            nat=np.asarray(func(),float)
        except Exception as e:
            fails.append((dim,oid,expr,'NATIVE_ERR',repr(e))); continue
        if len(nat)!=len(node):
            fails.append((dim,oid,expr,'LEN',len(nat),len(node))); continue
        nf=~np.isfinite(node); na=~np.isfinite(nat)
        # Node first finite may differ? strict; compare NaN mask
        mism=int(np.sum(nf!=na))
        both=~(nf|na)
        err=0.0
        if both.any():
            err=float(np.max(np.abs(node[both]-nat[both])))
            denom=np.maximum(1.0,np.abs(node[both]))
            rel=float(np.max(np.abs(node[both]-nat[both])/denom))
        else:
            rel=0.0
        maxerr=max(maxerr,err)
        # tolerance: abs 1e-9 relative 1e-7 (skew/kurt etc), NaN mask exact except numeric edge fuzz
        if mism>0 or rel>1e-7:
            fails.append((dim,oid,expr,'MISMATCH',f'nan_diff={mism}',f'max_abs={err:.3g}',f'rel={rel:.3g}',f'first={np.where(nf!=na)[0][:5].tolist()}',f'node={node[(nf!=na)][:2].tolist() if mism else None}',f'nat={nat[(nf!=na)][:2].tolist() if mism else None}'))
    print(f'cases={len(formulas)} fails={len(fails)} max_abs_err={maxerr:.3e}')
    for f in fails[:30]: print('FAIL', f)
    extreme = [
        ('ts_mean(x,3)', NB.roll_mean_vec, [np.finfo(float).max]*3, 3),
        ('wma(x,3)', NB.wma_vec, [1e308]*3, 3),
        ('ts_std(x,2)', NB.std_vec, [-1e200,1e200], 2),
        ('ts_r2(x,3)', NB.r2_vec, [-1e200,0,1e200], 3),
        ('ts_residual(x,3)', NB.residual_vec, [-1e200,0,1e200], 3),
    ]
    for expr, kernel, values, width in extreme:
        node = q.evaluate_formula(expr,{'x':values})['values_array']
        native = kernel(np.asarray(values,dtype=float),width)
        np.testing.assert_allclose(native,node,rtol=1e-12,atol=0,equal_nan=True,err_msg=expr)
    print(f'extreme-scale cases={len(extreme)} fails=0')
    probabilities = [5e-324, 1e-310, 1e-300, 1e-16, np.nextafter(1.0,0.0)]
    node_tail = q.evaluate_formula('probit(x)',{'x':probabilities})['values_array']
    np.testing.assert_allclose([NB._norm_ppf(x) for x in probabilities],node_tail,rtol=1e-12,atol=0)
    print(f'normal tail cases={len(probabilities)} fails=0')
    if args.output:
        registered = {o["name"] for o in q.catalog()["operators"]}
        passed, failed = set(), set()
        failed_cases = {(dim, oid, expr) for dim, oid, expr, *_ in fails}
        for dim, oid, expr, _ in meta:
            target = failed if (dim, oid, expr) in failed_cases else passed
            target.update(set(re.findall(r"([A-Za-z_]\w*)\(", expr)) & registered)
        args.output.write_text(json.dumps({"cases": len(formulas), "failed": len(fails), "max_abs_error": maxerr,
                                          "extreme_scale_cases": len(extreme),
                                          "normal_tail_cases": len(probabilities),
                                          "operators": sorted(passed - failed)}, indent=2) + "\n")
    sys.exit(1 if fails else 0)

if __name__ == '__main__':
    main()
