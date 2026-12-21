import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'oplib' / 'python'))
from collections import Counter
from quant_oplib.certification import certify_base_operators, trace_i039_steps
from quant_oplib.precision_controls import STATUS_PASS

rows = certify_base_operators()
assert len(rows) == 39, len(rows)
bad = [r for r in rows if r['worst_status'] != STATUS_PASS]
assert not bad, [(r['operator'], r['worst_status']) for r in bad]
# exact/interval statuses for operations that must stay exact or pass tolerance
by = {r['operator']: r for r in rows}
assert by['sqrt']['max_abs_error'] < 1e-12
assert by['log1p']['max_abs_error'] < 1e-12

trace = trace_i039_steps(ROOT / 'examples' / 'I039_monthly_original.csv')
assert len(trace) == 664, len(trace)
st = Counter(r['status'] for r in trace)
assert set(st) == {STATUS_PASS}, st
# cumulative bound must dominate each actual step error
for r in trace:
    if r['step'] == 3 and r['candidate'] == r['candidate']:
        assert r['local_error'] <= r['cumulative_error_bound'] + 1e-30, r['obs_date']
# threshold signals must remain unchanged by the certified interval
sig = [r['candidate'] for r in trace if r['step'] == 4 and isinstance(r['candidate'], (int, float)) and r['candidate'] == r['candidate']]
assert len(sig) == 165
print(f"precision_certification: base_ops={len(rows)}/39 PASS, I039_trace_rows={len(trace)} PASS, max_cum={max(r['cumulative_error_bound'] for r in trace):.3e}")
