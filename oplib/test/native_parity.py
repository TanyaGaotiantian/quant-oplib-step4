#!/usr/bin/env python3
"""Cross-check Numba native backend option formulas against Node quant-oplib."""
import sys, os, math, random, json
from datetime import date
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT.parent / 'pipeline' / 'scripts'))
import quant_oplib as q
from quant_oplib import native_backend as NB
from quant_oplib.precision_controls import calendar_lag_indices
import traversal as T

WINDOWS = T.WINDOWS

def cal_lag_index(dates, months=12):
    indices = calendar_lag_indices([date.fromisoformat(d) for d in dates], months)
    return np.array([-1 if i is None else i for i in indices], dtype=np.int64)

def main():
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
        'formulas':[{'id':0,'expr':'close > sma(close, 200)'}], 'options':{'allowedWindows':WINDOWS}})
    mask = np.array([np.nan if v is None else float(v) for v in mask_res['results'][0]['values']])
    # collect all option formulas (B/C/D/E/F) for every window; D only w uses; all include 10 windows
    formulas=[]; meta=[]
    def add(dim, oid, expr, func):
        formulas.append({'id':len(formulas),'expr':expr}); meta.append((dim,oid,expr,func))
    for o in T.B_OPTIONS:
        for k in WINDOWS:
            expr=o['fn']('x',k,'ref','macro')
            code=int(o['id'][1:])
            add('B',o['id'],expr, lambda c=code,k=k: NB.apply_B(c,x,k,cal_idx))
    for o in T.C_OPTIONS:
        for k in WINDOWS:
            expr=o['fn']('x',k,'ref','macro')
            code=int(o['id'][1:])
            add('C',o['id'],expr, lambda c=code,k=k: NB.apply_C(c,x,k,cal_idx))
    for o in T.D_OPTIONS:
        for k in WINDOWS:
            expr=o['fn']('x',k,'ref','macro')
            code=int(o['id'][1:])
            add('D',o['id'],expr, lambda c=code,k=k: NB.apply_D(c,x,k))
    for o in T.E_OPTIONS:
        for k in WINDOWS:
            expr=o['fn']('x',k,'ref','macro')
            code=int(o['id'][1:])
            add('E',o['id'],expr, lambda c=code,k=k: NB.apply_E(c,x,k))
    for o in T.F_OPTIONS:
        for k in WINDOWS:
            expr=o['fn']('x',k,'ref','macro')
            code=int(o['id'][1:])
            add('F',o['id'],expr, lambda c=code,k=k: NB.apply_F(c,x,k,ref,mask))
    cols=q._to_columns({'x':x,'ref':ref,'close':close,'open':close,'high':close,'low':close,'volume':close,'oi':close})
    # evaluate in batches
    res_map={}
    B=80
    for i in range(0,len(formulas),B):
        sub=formulas[i:i+B]
        rr=q.run_payload({'dates':dates_list,'columns':cols,'formulas':sub,'options':{'allowedWindows':WINDOWS,'includeValues':True}})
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
    sys.exit(1 if fails else 0)

if __name__ == '__main__':
    main()
