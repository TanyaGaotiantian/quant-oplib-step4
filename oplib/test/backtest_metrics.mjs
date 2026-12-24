import assert from 'node:assert/strict';
import { runBacktest } from '../src/backtest/index.mjs';

const close = (a, b, eps = 1e-10) => {
  assert.ok(typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= eps * Math.max(1, Math.abs(b)), `${a} != ${b}`);
};
const regimes = {
  position: 'CONTINUOUS', execution: 'SAME_CLOSE', rebalance: 'DAILY',
  cost: 'ZERO_COST', cash: 'ZERO_RETURN', end: 'MARK_TO_MARKET',
};
function run(metrics, { returns, benchmarkReturns, position, signal, turnover, extra = {}, evaluation = {} }) {
  const config = {
    id: 'metrics-test', regime: regimes, evaluation: { A: 4, riskFree: 0, ...evaluation }, metrics,
  };
  const data = { strategyReturns: returns, benchmarkReturns, extraData: 1, ...extra };
  if (position) data.position = position;
  if (signal) data.signal = signal;
  if (turnover) data.turnover = turnover;
  return runBacktest(config, data);
}

// ---------- 1) annual return, excess return, Sharpe, max drawdown, benchmark Sharpe ----------
{
  const r = [0.1, -0.2, 0.05, 0.05];
  const b = [0.02, 0.02, 0.02, 0.02];
  const pos = [1, 1, 0, 1];
  const res = run(['sharpe_ratio','excess_return','annual_return','max_drawdown','benchmark_sharpe','win_rate','holding_ratio','nonzero_ratio'],
    { returns: r, benchmarkReturns: b, position: pos, signal: [0, 1, 0, 1] });
  const VN = r.reduce((v, x) => v * (1 + x), 1);
  const BN = b.reduce((v, x) => v * (1 + x), 1);
  // annual return = V_N^(A/N) - 1 with A=N=4
  close(res.metrics.annual_return.value, VN - 1);
  close(res.metrics.excess_return.value, (VN - 1) - (BN - 1));
  // sample Sharpe ddof=1
  const mean = r.reduce((a, x) => a + x, 0) / r.length;
  const sd = Math.sqrt(r.reduce((a, x) => a + (x - mean) ** 2, 0) / (r.length - 1));
  close(res.metrics.sharpe_ratio.value, Math.sqrt(4) * mean / sd);
  const bmean = 0.02, bsd = 0;
  assert.equal(res.metrics.benchmark_sharpe.value, null, 'zero benchmark std must be null, not 0');
  // max drawdown on [1,1.1,0.88,0.924,0.9702]
  let nav = 1, peak = 1, mdd = 0;
  const navs = [1];
  for (const x of r) { nav *= 1 + x; peak = Math.max(peak, nav); mdd = Math.max(mdd, 1 - nav / peak); navs.push(nav); }
  close(res.metrics.max_drawdown.value, mdd);
  close(mdd, 0.2);
  // holding period win rate: held periods indices 0,1,3 => r: 0.1,-0.2,0.05 => 2/3
  close(res.metrics.win_rate.value, 2 / 3);
  close(res.metrics.holding_ratio.value, 3 / 4);
  close(res.metrics.nonzero_ratio.value, 0.5); // signal [0,1,0,1]
  // strategy nav identity from returns
  close(res.strategy.nav[res.strategy.nav.length - 1], VN);
}

// ---------- 2) signal duration / holding run lengths / open count / turnover (image example) ----------
{
  const seq = [0,0,1,1,1,0,0,1,1,1,1,0];
  const zero = new Array(12).fill(0);
  const turnover = [0,0,1,0,0,0,0,1,0,0,0,1]; // sum=3
  const res = run(['signal_mean_duration','avg_holding_all','avg_holding_hold','holding_ratio','open_count','open_frequency','annual_turnover'],
    { returns: zero, benchmarkReturns: zero, position: seq, signal: seq, turnover, evaluation: { A: 12 } });
  close(res.metrics.signal_mean_duration.value, 3.5);
  close(res.metrics.avg_holding_all.value, 2.4);
  close(res.metrics.avg_holding_hold.value, 3.5);
  close(res.metrics.holding_ratio.value, 7 / 12);
  assert.equal(res.metrics.open_count.value, 2);
  close(res.metrics.open_frequency.value, (12 / 12) * 2); // A/N * K = 1*2
  close(res.metrics.annual_turnover.value, (12 / 12) * 3);
  // open_frequency uses A/N * K_open another config A=24 would be 4
  const res2 = run(['open_frequency'], { returns: zero, benchmarkReturns: zero, position: seq, signal: seq, evaluation: { A: 24 } });
  close(res2.metrics.open_frequency.value, 2 * 2);
}

// ---------- 3) time availability ----------
{
  const r = [0.01, 0.01, 0.01];
  const avail = ['2024-01-01', '2024-01-03', null, '2024-01-04', 'bad'];
  const dec = ['2024-01-02', '2024-01-02', '2024-01-02', '2024-01-04', '2024-01-05'];
  const res = run(['time_availability'], { returns: r, benchmarkReturns: [0,0,0], extra: { availableAt: avail, decisionTimes: dec } });
  const m = res.metrics.time_availability;
  // valid: index0 (01-01<=01-02), index3 equal, index4 invalid missing; index1 late; index2 missing
  assert.equal(m.details.N, 5);
  assert.equal(m.details.validCount, 2);
  assert.equal(m.details.missingTimestampCount, 1);
  assert.equal(m.details.unparseableCount, 1);
  assert.equal(m.details.lateCount, 1);
  close(m.value, 2 / 5);
  assert.equal(m.details.passed, false);
  assert.ok(m.details.violations.length === 3);
  assert.equal(res.certification.passed, false);
  assert.equal(res.timeDependencyCheck.passed, false);
}

// ---------- 4) sharpe with annual-effective risk free and rf series ----------
{
  const r = [0.02, -0.01, 0.03, 0.01];
  const rfAnnual = 0.04;
  const rfPer = Math.pow(1 + rfAnnual, 1 / 4) - 1;
  const res = run(['sharpe_ratio'], { returns: r, benchmarkReturns: r, evaluation: { A: 4, riskFree: { type: 'ANNUAL_EFFECTIVE', rate: rfAnnual } } });
  const e = r.map(x => x - rfPer);
  const m = e.reduce((a,x)=>a+x,0)/e.length;
  const sd = Math.sqrt(e.reduce((a,x)=>a+(x-m)**2,0)/(e.length-1));
  close(res.metrics.sharpe_ratio.value, Math.sqrt(4) * m / sd);
  // riskFree series
  const rf = [0.01, 0.02, 0.0, 0.01];
  const res2 = run(['sharpe_ratio'], { returns: r, benchmarkReturns: r, evaluation: { A: 4, riskFree: { type: 'PER_PERIOD', series: rf } } });
  const e2 = r.map((x,i)=>x-rf[i]);
  const m2 = e2.reduce((a,x)=>a+x,0)/e2.length;
  const sd2 = Math.sqrt(e2.reduce((a,x)=>a+(x-m2)**2,0)/(e2.length-1));
  close(res2.metrics.sharpe_ratio.value, Math.sqrt(4) * m2 / sd2);
}

// ---------- 5) win rate modes and missing-value boundaries ----------
{
  const r = [0.02, -0.01, 0.0, 0.03];
  const pos = [1, 1, 0, 1];
  const base = run(['win_rate'], { returns: r, benchmarkReturns: r, position: pos, evaluation: { winRateMode: 'HOLDING_PERIOD' } });
  close(base.metrics.win_rate.value, 2 / 3); // held idx 0,1,3 -> +,-,+ => 2/3
  const all = run(['win_rate'], { returns: r, benchmarkReturns: r, position: pos, evaluation: { winRateMode: 'ALL_PERIOD' } });
  close(all.metrics.win_rate.value, 2 / 4); // >0 idx0,3 => 2/4
  const trade = run(['win_rate'], { returns: r, benchmarkReturns: r, position: pos, extra: { tradeReturns: [0.05, -0.02, 0.03, 0.01, -0.01] }, evaluation: { winRateMode: 'TRADE_LEVEL' } });
  close(trade.metrics.win_rate.value, 3 / 5);
  assert.throws(() => run(['win_rate'], { returns: r, benchmarkReturns: r, position: pos, evaluation: { winRateMode: 'TRADE_LEVEL' } }), /tradeReturns/);
  // zero std sharpe -> null
  const flat = run(['sharpe_ratio'], { returns: [0.01, 0.01, 0.01], benchmarkReturns: [0,0,0] });
  assert.equal(flat.metrics.sharpe_ratio.value, null);
  // missing return -> strict null for metric
  const miss = run(['annual_return'], { returns: [0.01, NaN, 0.02], benchmarkReturns: [0,0,0] });
  assert.equal(miss.metrics.annual_return.value, null);
  // empty position held for win rate -> denominator zero -> null
  const nohold = run(['win_rate'], { returns: [0.01, 0.02], benchmarkReturns: [0,0], position: [0,0] });
  assert.equal(nohold.metrics.win_rate.value, null);
}

// ---------- 6) signal sharpe independent return series override ----------
{
  const r = [0.01, 0.02, -0.01, 0.03];
  const sr = [0.05, -0.02, 0.01, 0.04];
  const res = run(['signal_sharpe', 'sharpe_ratio'], { returns: r, benchmarkReturns: r, extra: { signalReturns: sr } });
  const calc = (arr) => { const m = arr.reduce((a,x)=>a+x,0)/arr.length; const sd = Math.sqrt(arr.reduce((a,x)=>a+(x-m)**2,0)/(arr.length-1)); return Math.sqrt(4)*m/sd; };
  close(res.metrics.signal_sharpe.value, calc(sr));
  close(res.metrics.sharpe_ratio.value, calc(r));
  // without signalReturns signal_sharpe reuses strategy returns
  const res2 = run(['signal_sharpe'], { returns: r, benchmarkReturns: r });
  close(res2.metrics.signal_sharpe.value, calc(r));
}

// ---------- 7) reference implementation comparison (independent numpy-like loops) ----------
{
  const r = [0.03, -0.02, 0.015, 0.04, -0.01, 0.02, 0.005, -0.035, 0.06, 0.01];
  const b = [0.01, 0.005, 0.002, -0.01, 0.003, 0.004, -0.002, 0.006, 0.001, 0.002];
  const pos = [1,1,0,1,1,0,1,1,0,1];
  const res = run(['annual_return','excess_return','sharpe_ratio','benchmark_sharpe','max_drawdown','holding_ratio','open_count','win_rate'],
    { returns: r, benchmarkReturns: b, position: pos, signal: pos });
  const VN = r.reduce((v,x)=>v*(1+x),1), BN = b.reduce((v,x)=>v*(1+x),1);
  close(res.metrics.annual_return.value, Math.pow(VN, 4/10) - 1);
  close(res.metrics.excess_return.value, VN - BN);
  const sr = (arr) => { const m=arr.reduce((a,x)=>a+x,0)/arr.length; const sd=Math.sqrt(arr.reduce((a,x)=>a+(x-m)**2,0)/(arr.length-1)); return Math.sqrt(4)*m/sd; };
  close(res.metrics.sharpe_ratio.value, sr(r));
  close(res.metrics.benchmark_sharpe.value, sr(b));
  let nav=1, peak=1, mdd=0; for (const x of r){ nav*=1+x; peak=Math.max(peak,nav); mdd=Math.max(mdd,1-nav/peak); }
  close(res.metrics.max_drawdown.value, mdd);
  const held = pos.map((w,i)=>w!==0?r[i]:null).filter(x=>x!==null);
  close(res.metrics.holding_ratio.value, held.length/10);
  close(res.metrics.win_rate.value, held.filter(x=>x>0).length/held.length);
}
console.log('backtest_metrics: PASS');
