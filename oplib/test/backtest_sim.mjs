import assert from 'node:assert/strict';
import { runBacktest, validateBacktestConfig, compileBacktestConfig, executeBacktest } from '../src/backtest/index.mjs';

const close = (a, b, eps = 1e-9) => {
  assert.ok(typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= eps * Math.max(1, Math.abs(b)), `${a} != ${b}`);
};
function config(overrides = {}) {
  const base = {
    id: 'sim-test',
    regime: {
      position: 'LONG_ONLY', execution: 'SAME_CLOSE', rebalance: 'DAILY',
      cost: 'ZERO_COST', cash: 'ZERO_RETURN', end: 'MARK_TO_MARKET',
      ...(overrides.regime || {}),
    },
    benchmark: overrides.benchmark ?? { type: 'BUY_AND_HOLD' },
    evaluation: { A: 4, riskFree: 0, ...(overrides.evaluation || {}) },
    metrics: overrides.metrics ?? ['annual_return','excess_return','sharpe_ratio','max_drawdown','holding_ratio','open_count','avg_holding_all','avg_holding_hold','annual_turnover','win_rate'],
  };
  return base;
}

// 1) SAME_CLOSE basics + capital consistency
{
  const prices = [100, 110, 99, 120];
  const signal = [1, 1, 0, 1];
  const res = runBacktest(config(), { closePrices: prices, signal });
  assert.deepEqual(res.strategy.position, [1, 1, 0]);
  close(res.strategy.returns[0], 0.1);
  close(res.strategy.returns[1], -0.1);
  close(res.strategy.returns[2], 0);
  close(res.strategy.nav[0], 1); close(res.strategy.nav[1], 1.1); close(res.strategy.nav[2], 0.99); close(res.strategy.nav[3], 0.99);
  assert.equal(res.metrics.open_count.value, 1);
  close(res.metrics.holding_ratio.value, 2 / 3);
  close(res.metrics.avg_holding_hold.value, 2);
  close(res.metrics.avg_holding_all.value, 1.5);
  // capital consistency: final nav = product(1+returns)
  const prod = res.strategy.returns.reduce((v, x) => v * (1 + x), 1);
  close(res.strategy.finalNav, prod);
}

// 2) execution delays
{
  const prices = [100, 110, 99, 120];
  const signal = [1, 0, 1, 1];
  const nextClose = runBacktest(config({ regime: { execution: 'NEXT_CLOSE' } }), { closePrices: prices, signal });
  assert.deepEqual(nextClose.strategy.position, [0, 1, 0]); // w1=0, w2=signal0=1, w3=signal1=0
  const same = runBacktest(config(), { closePrices: prices, signal });
  assert.deepEqual(same.strategy.position, [1, 0, 1]);

  const openPrices = [100, 105, 100, 118];
  const nextOpen = runBacktest(config({ regime: { execution: 'NEXT_OPEN' } }), { closePrices: prices, openPrices, signal });
  // independent expected recursion
  const N = prices.length - 1; let nav = 1, prevW = 0; const expRet = [], expPos = [];
  for (let t = 1; t <= N; t++) {
    const w = signal[t - 1];
    const rOn = openPrices[t] / prices[t - 1] - 1;
    const rId = prices[t] / openPrices[t] - 1;
    const onF = t === 1 ? 1 : 1 + prevW * rOn;
    const idF = 1 + w * rId;
    const navNow = nav * onF * idF;
    expRet.push(navNow / nav - 1); expPos.push(w); nav = navNow; prevW = w;
  }
  assert.deepEqual(nextOpen.strategy.position, expPos);
  for (let i = 0; i < N; i++) close(nextOpen.strategy.returns[i], expRet[i]);
  close(nextOpen.strategy.finalNav, nav);
  // missing openPrices rejected
  assert.throws(() => runBacktest(config({ regime: { execution: 'NEXT_OPEN' } }), { closePrices: prices, signal }), /openPrices/);
}

// 3) position regimes
{
  const prices = [100, 100, 100, 100];
  const signal = [-1, 0.5, 2, 0];
  const lo = runBacktest(config({ regime: { position: 'LONG_ONLY' }, metrics: ['holding_ratio'] }), { closePrices: prices, signal });
  assert.deepEqual(lo.strategy.position, [0, 0.5, 1]);
  const ls = runBacktest(config({ regime: { position: 'LONG_SHORT' }, metrics: ['holding_ratio'] }), { closePrices: prices, signal });
  assert.deepEqual(ls.strategy.position, [-1, 0.5, 1]);
  const cont = runBacktest(config({ regime: { position: 'CONTINUOUS' }, metrics: ['holding_ratio'] }), { closePrices: prices, signal });
  assert.deepEqual(cont.strategy.position, [-1, 0.5, 2]);
  const lev = runBacktest(config({ regime: { position: { type: 'LONG_SHORT', leverage: 2 } }, metrics: ['holding_ratio'] }), { closePrices: prices, signal: [-3, 0.5, 2, 0] });
  assert.deepEqual(lev.strategy.position, [-2, 0.5, 2]);
}

// 4) cost regimes + capital consistency
{
  const prices = [100, 110, 121];
  const signal = [1, 1, 0];
  const prop = runBacktest(config({ regime: { cost: { type: 'PROPORTIONAL', rate: 0.01 } } }), { closePrices: prices, signal });
  // t1: entry cost 0.01, gross 0.1 -> nav1 = 0.99*1.1
  close(prop.strategy.costSeries[0], 0.01);
  close(prop.strategy.costSeries[1], 0);
  close(prop.strategy.turnover[0], 1);
  close(prop.strategy.turnover[1], 0);
  close(prop.strategy.nav[1], 0.99 * 1.1);
  close(prop.strategy.nav[2], 0.99 * 1.1 * 1.1);
  close(prop.strategy.returns[0], 0.99 * 1.1 - 1);
  close(prop.strategy.returns[1], 0.1);
  close(prop.metrics.annual_return.value, Math.pow(prop.strategy.nav[2], 4 / 2) - 1);
  // asymmetric: buy 2%, sell 1%, deltas [1,-1,1] over 3 periods
  const asym = runBacktest(config({ regime: { cost: { type: 'ASYMMETRIC', buyRate: 0.02, sellRate: 0.01 } }, metrics: ['annual_return'] }),
    { closePrices: [100, 100, 100, 100], signal: [1, 0, 1, 0] });
  assert.deepEqual(asym.strategy.position, [1, 0, 1]);
  close(asym.strategy.costSeries[0], 0.02);
  close(asym.strategy.costSeries[1], 0.01);
  close(asym.strategy.costSeries[2], 0.02);
  close(asym.strategy.turnover[0], 1); close(asym.strategy.turnover[1], 1); close(asym.strategy.turnover[2], 1);
  const prod = asym.strategy.returns.reduce((v, x) => v * (1 + x), 1);
  close(asym.strategy.finalNav, prod);
  close(prod, 0.98 * 0.99 * 0.98);
}

// 5) rebalance scheduling
{
  const dates = ['2024-01-01', '2024-01-02', '2024-01-08', '2024-01-09'];
  const prices = [100, 100, 100, 100];
  const signal = [1, 0, 0, 1];
  const weekly = runBacktest(config({ regime: { rebalance: 'WEEKLY' }, metrics: ['open_count'] }), { closePrices: prices, signal, dates });
  // scheduled [1,1,0,0] -> positions periods w1..w3 = [1,1,0]
  assert.deepEqual(weekly.strategy.position, [1, 1, 0]);
  const monthly = runBacktest(config({ regime: { rebalance: 'MONTHLY' }, metrics: ['open_count'] }), { closePrices: prices, signal, dates });
  // all Jan, scheduled [1,1,1,1] -> positions [1,1,1]
  assert.deepEqual(monthly.strategy.position, [1, 1, 1]);
  assert.throws(() => runBacktest(config({ regime: { rebalance: 'WEEKLY' }, metrics: ['open_count'] }), { closePrices: prices, signal }), /dates/);
}

// 6) cash INTEREST_RETURN
{
  const prices = [100, 110, 121];
  const signal = [0, 1, 1]; // w1=0, w2=1
  const res = runBacktest(config({ regime: { cash: { type: 'INTEREST_RETURN', annualRate: 0.04 } }, metrics: ['annual_return'] }),
    { closePrices: prices, signal });
  const q = Math.pow(1.04, 1 / 4) - 1;
  assert.deepEqual(res.strategy.position, [0, 1]);
  close(res.strategy.grossReturns[0], q);
  close(res.strategy.nav[1], 1 + q);
  close(res.strategy.grossReturns[1], 0.1);
  close(res.strategy.nav[2], (1 + q) * 1.1);
  // cash benchmark uses same conversion and broadcast
  const benchCfg = config({ benchmark: { type: 'CASH', annualRate: 0 } });
  const benchRes = runBacktest(benchCfg, { closePrices: prices, signal });
  assert.deepEqual(benchRes.benchmark.returns, [0, 0]);
}

// 7) FORCE_CLOSE vs MARK_TO_MARKET
{
  const prices = [100, 110];
  const signal = [1, 1];
  const mtm = runBacktest(config({ regime: { cost: { type: 'PROPORTIONAL', rate: 0.01 } }, metrics: ['annual_return','max_drawdown'] }), { closePrices: prices, signal });
  close(mtm.strategy.finalNav, 0.99 * 1.1);
  const fc = runBacktest(config({ regime: { cost: { type: 'PROPORTIONAL', rate: 0.01 }, end: { type: 'FORCE_CLOSE', feeRate: 0.02 } }, metrics: ['annual_return','max_drawdown'] }), { closePrices: prices, signal });
  const expFinal = 0.99 * 1.1 * (1 - 0.02);
  close(fc.strategy.finalNav, expFinal);
  close(fc.strategy.nav[1], expFinal);
  close(fc.strategy.returns[0], expFinal - 1);
  close(fc.metrics.annual_return.value, Math.pow(expFinal, 4) - 1);
  assert.equal(fc.strategy.finalPosition, 0);
  assert.equal(mtm.strategy.finalPosition, 1);
}

// 8) benchmarks
{
  const basePrices = [100, 110, 99];
  const zeroSignal = [0, 0, 0];
  // BUY_AND_HOLD
  const bh = runBacktest(config({ metrics: ['annual_return'] }), { closePrices: basePrices, signal: zeroSignal });
  close(bh.benchmark.returns[0], 0.1); close(bh.benchmark.returns[1], -0.1);
  // EXTERNAL_INDEX
  const ext = runBacktest(config({ benchmark: { type: 'EXTERNAL_INDEX' }, metrics: ['excess_return'] }),
    { closePrices: basePrices, signal: zeroSignal, benchmarkIndex: [200, 210, 189] });
  close(ext.benchmark.returns[0], 0.05); close(ext.benchmark.returns[1], -0.1);
  // CASH
  const cash = runBacktest(config({ benchmark: { type: 'CASH', cashReturns: [0.01, 0.02] }, metrics: ['excess_return'] }),
    { closePrices: basePrices, signal: zeroSignal });
  assert.deepEqual(cash.benchmark.returns, [0.01, 0.02]);
  // FIXED_WEIGHT (period-major [N][K])
  const fw = runBacktest(config({ benchmark: { type: 'FIXED_WEIGHT', weights: [0.4, 0.6] }, metrics: ['excess_return'] }),
    { strategyReturns: [0, 0], assetReturns: [[0.1, -0.05], [0.02, 0.03]] });
  // direct return mode: N=2, decisionSignal [0,0,0]? signal length N+1=3 yes
  close(fw.benchmark.returns[0], 0.01);
  close(fw.benchmark.returns[1], 0.026);
  // INITIAL_PORTFOLIO recursion
  const ip = runBacktest(config({ benchmark: { type: 'INITIAL_PORTFOLIO', initialWeights: [0.5, 0.5] }, metrics: ['excess_return'] }),
    { strategyReturns: [0, 0], assetReturns: [[0.1, 0.0], [-0.05, 0.1]] });
  close(ip.benchmark.returns[0], 0.05);
  const w1 = [0.5 * 1.1 / 1.05, 0.5 * 1.0 / 1.05];
  close(ip.benchmark.returns[1], w1[0] * -0.05 + w1[1] * 0.1);
  // weight validation
  assert.throws(() => validateBacktestConfig(config({ benchmark: { type: 'INITIAL_PORTFOLIO', initialWeights: [0.2, 0.2] } })), /sum to 1/);
}

// 9) time dependency availability check & strict lookahead
{
  const prices = [100, 101, 102, 103];
  const signal = [1, 0, 1, 1];
  const dates = ['2024-01-01','2024-01-02','2024-01-03','2024-01-04'];
  const avail = ['2024-01-01','2024-01-02','2024-01-05','2024-01-04'];
  const cfg = config({ metrics: ['max_drawdown','time_availability'], evaluation: { requireTimestamps: false } });
  const res = runBacktest(cfg, { closePrices: prices, signal, dates, availableAt: avail, decisionTimes: dates });
  assert.equal(res.certification.passed, false);
  assert.equal(res.timeDependencyCheck.checked, true);
  assert.equal(res.timeDependencyCheck.passed, false);
  assert.ok(res.timeDependencyCheck.violations.some(v => v.reason === 'available_after_decision'));
  const cfgStrict = config({ metrics: ['max_drawdown'], evaluation: { strictAvailability: true } });
  assert.throws(() => runBacktest(cfgStrict, { closePrices: prices, signal, dates, availableAt: avail, decisionTimes: dates }), (e) => e.code === 'E_LOOKAHEAD');
  // valid timestamps pass
  const ok = runBacktest(config({ metrics: ['max_drawdown','time_availability'] }), { closePrices: prices, signal, dates, availableAt: dates, decisionTimes: dates });
  assert.equal(ok.certification.passed, true);
  assert.equal(ok.metrics.time_availability.passed, true);
  close(ok.metrics.time_availability.value, 1);
  // per-symbol availability map
  const cfgMap = config({ metrics: ['max_drawdown'] });
  const resMap = runBacktest(cfgMap, { closePrices: prices, signal, dates, decisionTimes: dates, availableAt: { signal: avail, closePrices: dates } });
  assert.equal(resMap.timeDependencyCheck.passed, false);
}

// 10) deterministic execution & machine-readable AST retained
{
  const cfg = config({ regime: { cost: { type: 'PROPORTIONAL', rate: 0.005 } } });
  const data = { closePrices: [100,101,102,100,104,105,103,106], signal: [1,0,1,1,0,1,1,0], dates: Array.from({length:8},(_,i)=>`2024-01-0${i+1}`) };
  const a = runBacktest(cfg, data);
  const b = runBacktest(cfg, data);
  assert.deepEqual(a, b);
  assert.equal(a.compiled.ast.module, 'quant-oplib-backtest-ast');
  assert.ok(a.compiled.expansionEvidence.structuredControlNodes.ASOF_ALIGN >= 1);
  assert.ok(a.compiled.expansionEvidence.structuredControlNodes.EXECUTION_ALIGN >= 1);
  assert.ok(a.compiled.expansionEvidence.structuredControlNodes.REBALANCE_MASK >= 1);
  assert.ok(a.compiled.expansionEvidence.structuredControlNodes.SCAN >= 1);
  assert.ok(a.compiled.expansionEvidence.structuredControlNodes.STATE_TRANSITION >= 1);
  assert.ok(a.compiled.expansionEvidence.structuredControlNodes.TRADE_GROUP >= 1);
  assert.ok(a.compiled.expansionEvidence.baseNodes.calls.pow >= 1);
  assert.ok(a.compiled.cse.sharedCount >= 1);
  assert.equal(a.compiled.timeDependencies.derivedFromAst, true);
  assert.equal(a.compiled.timeDependencies.causalAll, true);
  assert.ok(Array.isArray(a.compiled.ambiguities) && a.compiled.ambiguities.length > 0);
  assert.ok(Array.isArray(a.strategy.tradeGroups));
  assert.ok(a.strategy.transitions && Array.isArray(a.strategy.transitions.open));
  assert.ok(!JSON.stringify(a.compiled.ast.trading).includes('simulate_trading'));
  // compile + execute separate APIs equal runBacktest
  const compiled = compileBacktestConfig(cfg, { data });
  const res = executeBacktest(compiled, data);
  assert.deepEqual(res, a);
}

console.log('backtest_sim: PASS');
