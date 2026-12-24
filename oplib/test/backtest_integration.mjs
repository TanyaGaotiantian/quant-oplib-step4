import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import {
  runBacktest, runBacktestBatch, validateBacktestConfig, compileBacktestConfig, executeBacktest,
  serializeBacktestPlan, deserializeBacktestPlan, METRICS, cst, ctrl, sym, op,
} from '../src/backtest/index.mjs';
import { hashCanonicalForTest } from './backtest_test_helpers.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');
const close = (a, b, eps = 1e-10) => assert.ok(typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) <= eps * Math.max(1, Math.abs(b)), `${a} != ${b}`);
const zero = n => new Array(n).fill(0);
const regimes = { position: 'CONTINUOUS', execution: 'SAME_CLOSE', rebalance: 'DAILY', cost: 'ZERO_COST', cash: 'ZERO_RETURN', end: 'MARK_TO_MARKET' };
function pre(metrics, { returns, benchmarkReturns = zero(returns.length), position = zero(returns.length), signal = zero(returns.length), turnover, extra = {}, evaluation = {}, regime = regimes, benchmark } = {}) {
  const config = { id: 'it', regime, evaluation: { A: 4, riskFree: 0, ...evaluation }, metrics };
  if (benchmark) config.benchmark = benchmark;
  const data = { strategyReturns: returns, benchmarkReturns, position, signal, ...extra };
  if (turnover) data.turnover = turnover;
  return runBacktest(config, data);
}

// ===== A. ZIP migration sample compatibility (§17.4) =====
{
  const payload = JSON.parse(fs.readFileSync(path.join(root, 'examples/backtest_sample.json'), 'utf8'));
  const res = runBacktest(payload.config, payload.data);
  assert.equal(res.N, 9);
  assert.equal(res.metrics.open_count.value, 4);
  close(res.metrics.nonzero_ratio.value, 5 / 9);
  close(res.metrics.signal_mean_duration.value, 1.25);
  close(res.metrics.avg_holding_all.value, 9 / 7);
  close(res.metrics.avg_holding_hold.value, 1.25);
  close(res.metrics.sharpe_ratio.value, 12.353297203423244);
  close(res.metrics.excess_return.value, 0.027996738312830116);
  close(res.metrics.max_drawdown.value, 0.0005, 1e-12);
  assert.equal(res.certification.passed, true);
  assert.equal(res.productionReady, false, 'unconfirmed business rules must not be marked production ready');
  assert.ok(res.unresolvedConfirmations.includes('U01'));
}

// ===== B. Formula edge cases for all 16 metrics (§17.2) =====
{
  // All-zero signal and position
  const zeroRes = pre(METRICS.map(m => m.id), { returns: [-0.01, 0.01] });
  assert.equal(zeroRes.metrics.nonzero_ratio.value, 0);
  assert.equal(zeroRes.metrics.holding_ratio.value, 0);
  assert.equal(zeroRes.metrics.open_count.value, 0);
  assert.equal(zeroRes.metrics.open_frequency.value, 0);
  assert.equal(zeroRes.metrics.avg_holding_hold.value, null);
  assert.equal(zeroRes.metrics.avg_holding_hold.reason, 'missing_input_or_no_segments');
  close(zeroRes.metrics.avg_holding_all.value, 2); // one zero segment covering all periods
  assert.equal(zeroRes.metrics.signal_mean_duration.value, null);
  assert.equal(zeroRes.metrics.win_rate.value, null);
  assert.equal(zeroRes.metrics.win_rate.reason, 'no_held_periods');
  assert.equal(zeroRes.metrics.annual_turnover.value, 0);
  assert.equal(zeroRes.metrics.time_availability.value, null);
  assert.equal(zeroRes.certification.passed, false);

  // All-held, negative returns and zero std
  const flat = pre(['win_rate', 'holding_ratio', 'sharpe_ratio', 'max_drawdown', 'annual_return'], {
    returns: [-0.01, 0.01], position: [1, 1], signal: [1, 1], evaluation: { A: 2 },
  });
  close(flat.metrics.win_rate.value, 0.5);
  close(flat.metrics.holding_ratio.value, 1);
  close(flat.metrics.max_drawdown.value, 0.01);
  close(flat.metrics.annual_return.value, (1 - 0.01) * 1.01 - 1);
  close(flat.metrics.sharpe_ratio.value, 0);
  const zeroStd = pre(['sharpe_ratio'], { returns: [0.01, 0.01], position: [1, 1] });
  assert.equal(zeroStd.metrics.sharpe_ratio.value, null);
  assert.equal(zeroStd.metrics.sharpe_ratio.reason, 'zero_std');

  // Long-short position with nonzero risk-free rate and benchmark change
  const ls = pre(['sharpe_ratio', 'benchmark_sharpe', 'excess_return', 'max_drawdown', 'win_rate'], {
    returns: [0.03, -0.02, 0.01], benchmarkReturns: [0.01, 0.01, 0.01], position: [-1, 1, -1], signal: [-1, 1, -1],
    evaluation: { A: 3, riskFree: { type: 'PER_PERIOD', rate: 0.005 } },
  });
  const e = [0.03 - 0.005, -0.02 - 0.005, 0.01 - 0.005];
  const mean = e.reduce((a, b) => a + b, 0) / 3;
  const sd = Math.sqrt(e.reduce((a, b) => a + (b - mean) ** 2, 0) / 2);
  close(ls.metrics.sharpe_ratio.value, Math.sqrt(3) * mean / sd);
  close(ls.metrics.excess_return.value, 1.03 * 0.98 * 1.01 - Math.pow(1.01, 3));
  // holding-period win rate for position [-,+,-]: returns 0.03,-0.02,0.01 => 2/3
  close(ls.metrics.win_rate.value, 2 / 3);

  // Single open, multiple open/close, missing value strict propagation
  const single = pre(['open_count', 'open_frequency', 'signal_mean_duration'], {
    returns: [0.01, 0.01, 0.01, 0.01], position: [0, 1, 1, 0], signal: [0, 1, 1, 0], evaluation: { A: 4 },
  });
  assert.equal(single.metrics.open_count.value, 1);
  close(single.metrics.open_frequency.value, 1);
  assert.equal(single.metrics.signal_mean_duration.value, 2);
  const multi = pre(['open_count', 'avg_holding_all', 'avg_holding_hold'], {
    returns: zero(8), position: [1, 0, 1, 1, 0, -1, 0, 1], signal: [1, 0, 1, 1, 0, -1, 0, 1],
  });
  assert.equal(multi.metrics.open_count.value, 4);
  assert.ok(multi.metrics.avg_holding_all.value > 0);
  // Missing value: strict null, never silently filled with 0
  const missing = pre(['annual_return', 'max_drawdown', 'sharpe_ratio', 'win_rate'], {
    returns: [0.01, NaN, 0.02], position: [1, 1, 1],
  });
  assert.equal(missing.metrics.annual_return.value, null);
  assert.equal(missing.metrics.max_drawdown.value, null);
  assert.equal(missing.metrics.sharpe_ratio.value, null);
  assert.equal(missing.metrics.win_rate.value, null);
  assert.ok(missing.metrics.annual_return.reason.includes('missing'));
  // TRADE_LEVEL requires explicit tradeReturns; empty completed trades -> null not 0
  const tlEmpty = pre(['win_rate'], { returns: [0.01], benchmarkReturns: [0], position: [1], evaluation: { winRateMode: 'TRADE_LEVEL' }, extra: { tradeReturns: [] } });
  assert.equal(tlEmpty.metrics.win_rate.value, null);
  // Nonzero timestamps required for time_availability; missing timestamp counted
  const avail = pre(['time_availability'], {
    returns: [0.01, 0.01], benchmarkReturns: [0, 0], extra: {
      availableAt: ['2024-01-01', null, 'bad'], decisionTimes: ['2024-01-02', '2024-01-02', '2024-01-02'],
    },
  });
  assert.equal(avail.metrics.time_availability.details.missingTimestampCount, 1);
  assert.equal(avail.metrics.time_availability.details.unparseableCount, 1);
  assert.equal(avail.metrics.time_availability.details.lateCount, 0);
  assert.equal(avail.metrics.time_availability.value, 1 / 3);
}

// ===== C. AST structure, production-path proof, serialization, regime subtree isolation =====
{
  const payload = JSON.parse(fs.readFileSync(path.join(root, 'examples/backtest_sample.json'), 'utf8'));
  const compiled = compileBacktestConfig(payload.config, { data: payload.data });
  // No unbound slots / unresolved refs
  const json = JSON.stringify(compiled.compiledAst);
  assert.ok(!json.includes('"type":"slot"'));
  const refIds = new Set();
  (function collectRefs(node) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) { node.forEach(collectRefs); return; }
    if (node.type === 'ref') refIds.add(node.id);
    if (Array.isArray(node.args)) node.args.forEach(collectRefs);
    if (node.params) Object.values(node.params).forEach(collectRefs);
  })(compiled.compiledAst);
  for (const id of refIds) assert.ok(Object.hasOwn(compiled.shared, id), `unresolved ref ${id}`);
  // Serialization round trip preserves values and hash
  const plan = serializeBacktestPlan(compiled);
  const plan2 = typeof plan === 'string' ? JSON.parse(plan) : plan;
  const restored = deserializeBacktestPlan(plan2);
  const res1 = executeBacktest(compiled, payload.data);
  const res2 = executeBacktest(restored, payload.data);
  assert.equal(res1.metricsList.length, 16);
  assert.equal(res2.metricsList.length, 16);
  for (let i = 0; i < 16; i++) {
    const a = res1.metricsList[i].value, b = res2.metricsList[i].value;
    if (typeof a === 'number' && typeof b === 'number') close(a, b);
    else assert.equal(a, b);
  }
  assert.equal(res1.compiled.astHash, res2.compiled.astHash);
  assert.equal(res1.strategy.finalNav, res2.strategy.finalNav);
  // Proof that compiled AST actually enters production evaluation: mutate metric AST root
  const mutated = deserializeBacktestPlan(serializeBacktestPlan(compiled));
  mutated.metricAsts.max_drawdown = cst(0.123456);
  const mres = executeBacktest(mutated, payload.data);
  assert.equal(mres.metrics.max_drawdown.value, 0.123456, 'executeBacktest must use compiled metric AST');
  // Switching cost regime changes trading subtree only; upper metric ASTs and benchmark AST unchanged
  const cfgCost = { ...payload.config, regime: { ...payload.config.regime, cost: { type: 'PROPORTIONAL', rate: 0.001 } } };
  const compiledCost = compileBacktestConfig(cfgCost, { data: payload.data });
  assert.notEqual(compiledCost.astHash, compiled.astHash);
  assert.equal(hashCanonicalForTest(compiledCost.metricAsts.sharpe_ratio.ast), hashCanonicalForTest(compiled.metricAsts.sharpe_ratio.ast));
  assert.equal(hashCanonicalForTest(compiledCost.metricAsts.max_drawdown.ast), hashCanonicalForTest(compiled.metricAsts.max_drawdown.ast));
  assert.equal(hashCanonicalForTest(compiledCost.benchmarkAst), hashCanonicalForTest(compiled.benchmarkAst));
  assert.notEqual(hashCanonicalForTest(compiledCost.tradingAst), hashCanonicalForTest(compiled.tradingAst));
}

// ===== D. Time availability per source, timezone parsing, future perturbation =====
{
  const dates = ['2024-01-01','2024-01-02','2024-01-03','2024-01-04'];
  const prices = [100, 101, 102, 103];
  const signal = [1, 0, 1, 1];
  const cfg = { id: 'pit', regime: { ...regimes }, benchmark: { type: 'BUY_AND_HOLD' }, evaluation: { A: 4, riskFree: 0 }, metrics: ['max_drawdown', 'time_availability'] };
  // Per-source map: signal late on row 2, closePrices fine; unused cashReturns late should be ignored
  const res = runBacktest(cfg, {
    dates, closePrices: prices, signal,
    decisionTimes: dates,
    availableAt: {
      signal: ['2024-01-01T00:00:00Z', '2024-01-02T00:00:00Z', '2024-01-05T00:00:00+08:00', '2024-01-04T00:00:00Z'],
      closePrices: dates,
      cashReturns: ['2024-02-01T00:00:00Z', '2024-02-01T00:00:00Z', '2024-02-01T00:00:00Z', '2024-02-01T00:00:00Z'],
    },
  });
  // 2024-01-05T00:00+08:00 == 2024-01-04T16:00Z > 2024-01-03 decision -> late
  assert.equal(res.timeDependencyCheck.passed, false);
  assert.ok(res.timeDependencyCheck.violations.some(v => v.source === 'signal' && v.index === 2 && v.reason === 'available_after_decision'));
  assert.ok(!res.timeDependencyCheck.violations.some(v => v.source === 'cashReturns'));
  assert.ok(res.metrics.time_availability.details.bySource.signal.passed === false);
  assert.ok(res.metrics.time_availability.details.bySource.closePrices.passed === true);
  assert.ok(!('cashReturns' in res.metrics.time_availability.details.bySource));
  assert.equal(res.certification.passed, false);
  // Future perturbation test: altering future prices/signals must not change historical positions/returns/nav
  const baseData = { closePrices: [100,101,103,102,104,105,107,106,108,109,111], signal: [1,0,1,1,0,1,0,0,1,1,0], dates: Array.from({length:11},(_,i)=>`2024-01-${String(i+1).padStart(2,'0')}`) };
  const cfg2 = { id: 'causal', regime: { ...regimes }, benchmark: { type: 'BUY_AND_HOLD' }, evaluation: { A: 4, riskFree: 0 }, metrics: ['annual_return'] };
  const base = runBacktest(cfg2, baseData);
  const cut = 5;
  const future = JSON.parse(JSON.stringify(baseData));
  for (let i = cut + 2; i < future.closePrices.length; i++) future.closePrices[i] *= 3.7;
  for (let i = cut + 2; i < future.signal.length; i++) future.signal[i] = 1 - future.signal[i];
  const pert = runBacktest(cfg2, future);
  assert.deepEqual(pert.strategy.position.slice(0, cut + 2), base.strategy.position.slice(0, cut + 2));
  assert.deepEqual(pert.strategy.returns.slice(0, cut + 1), base.strategy.returns.slice(0, cut + 1));
  assert.deepEqual(pert.strategy.nav.slice(0, cut + 2), base.strategy.nav.slice(0, cut + 2));
  // Duplicate / non-increasing dates must fail explicitly
  const dup = { ...baseData, dates: baseData.dates.map((d,i)=> i===3 ? baseData.dates[2] : d) };
  assert.throws(() => runBacktest({ ...cfg2, regime: { ...regimes, rebalance: 'WEEKLY' } }, dup), (e) => e.code === 'E_BAD_TIME');
}

// ===== E. Force close consistency, NEXT_OPEN cost, trade-level boundary =====
{
  const cfg = {
    id: 'fc', regime: { ...regimes, cost: { type: 'PROPORTIONAL', rate: 0.01 }, end: { type: 'FORCE_CLOSE', feeRate: 0.02 } },
    benchmark: { type: 'BUY_AND_HOLD' }, evaluation: { A: 4, riskFree: 0 },
    metrics: ['annual_turnover', 'max_drawdown', 'annual_return'],
  };
  const prices = [100, 110, 121, 133.1];
  const signal = [1, 1, 1, 1];
  const res = runBacktest(cfg, { closePrices: prices, signal });
  const N = res.N;
  const pos = res.strategy.position;
  const lastPos = pos[N - 1];
  const prevNav = res.strategy.nav[N - 1]; // V_{N-1} (nav has V0 at index0)
  const exitRate = Math.abs(lastPos) * 0.02;
  const lastEntryCost = res.strategy.costSeries[N - 1]; // combined cost rate after end regime
  // Force-close cost is combined into the last period cost rate and NAV identity
  close(res.strategy.finalNav, prevNav * (1 - res.strategy.costSeries[N - 1]) * (1 + res.strategy.grossReturns[N - 1]));
  // Direct identity: final NAV = product(1+net returns)
  const prod = res.strategy.returns.reduce((v, x) => v * (1 + x), 1);
  close(res.strategy.finalNav, prod);
  // Turnover includes entry delta + exit |lastPos|
  const prevPos = N >= 2 ? pos[N - 2] : 0;
  close(res.strategy.turnover[N - 1], Math.abs(lastPos - prevPos) + Math.abs(lastPos));
  assert.ok(res.strategy.tradeGroups.length >= 1);
  const lastGroup = res.strategy.tradeGroups[res.strategy.tradeGroups.length - 1];
  assert.equal(lastGroup.forcedClose, true);
  assert.equal(lastGroup.exitIndex, N);
  close(lastGroup.exitCostRate, exitRate);
  // Annual turnover uses updated turnover series including exit
  close(res.metrics.annual_turnover.value, (4 / N) * res.strategy.turnover.reduce((a, b) => a + Math.abs(b), 0));
  assert.equal(res.strategy.finalPosition, 0);
  // NEXT_OPEN cost charged at open on NAV after overnight
  const prices2 = [100, 110, 99, 120];
  const open2 = [100, 105, 100, 118];
  const signal2 = [1, 0, 1, 1];
  const cfgNo = { id: 'no', regime: { ...regimes, execution: 'NEXT_OPEN', cost: { type: 'PROPORTIONAL', rate: 0.01 } }, benchmark: { type: 'BUY_AND_HOLD' }, evaluation: { A: 4, riskFree: 0 }, metrics: ['max_drawdown'] };
  const no = runBacktest(cfgNo, { closePrices: prices2, openPrices: open2, signal: signal2 });
  let nav = 1, prevW = 0;
  for (let i = 0; i < 3; i++) {
    const w = signal2[i];
    const rOn = i === 0 ? 0 : open2[i + 1] / prices2[i] - 1;
    const rId = prices2[i + 1] / open2[i + 1] - 1;
    const onF = 1 + prevW * rOn;
    const idF = 1 + w * rId;
    const costRate = Math.abs(w - prevW) * 0.01;
    nav = nav * onF * (1 - costRate) * idF;
    close(no.strategy.nav[i + 1], nav);
    prevW = w;
  }
  // NEXT_OPEN + INTEREST_RETURN remains rejected without broad bypass
  const badCfg = { ...cfgNo, regime: { ...cfgNo.regime, cash: { type: 'INTEREST_RETURN', annualRate: 0.02 } }, evaluation: { A: 4, riskFree: 0, confirmedBusinessRules: ['U02', 'U05'] } };
  assert.throws(() => validateBacktestConfig(badCfg), (e) => e.code === 'E_INCOMPATIBLE_REGIME');
  // TRADE_LEVEL external tradeReturns supported, missing raises explicit data field error
  const tl = pre(['win_rate'], { returns: [0.01], position: [1], evaluation: { winRateMode: 'TRADE_LEVEL' }, extra: { tradeReturns: [0.02, -0.01, 0.03] } });
  close(tl.metrics.win_rate.value, 2 / 3);
  assert.throws(() => pre(['win_rate'], { returns: [0.01], position: [1], evaluation: { winRateMode: 'TRADE_LEVEL' } }), (e) => e.code === 'E_MISSING_DATA' && /tradeReturns/.test(e.message));
}

// ===== F. Schema aliases, missing fields, production confirmation, determinism, CSE cache, CLI =====
{
  const payload = JSON.parse(fs.readFileSync(path.join(root, 'examples/backtest_sample.json'), 'utf8'));
  // Alias-normalized input gives same deterministic result; mapping recorded
  const aliasConfig = {
    id: 'alias', trading: {
      positionRegime: 'LONG_ONLY', executionRegime: 'SAME_CLOSE', rebalanceFrequency: 'DAILY',
      costRegime: { id: 'PROPORTIONAL', rate: 0.0005 }, cashRegime: 'ZERO_RETURN', endRegime: 'MARK_TO_MARKET',
    },
    benchmarkSystem: { id: 'BUY_AND_HOLD' },
    eval: { annualizationFactor: 252, riskFree: { type: 'ANNUAL_EFFECTIVE', rate: 0.02 }, win_rate_mode: 'HOLDING_PERIOD' },
    metricIds: 'all',
  };
  const aliasData = {
    close: payload.data.closePrices, standardized_signal: payload.data.signal, dates: payload.data.dates,
    available_at: payload.data.availableAt, decision_at: payload.data.decisionTimes,
  };
  const a = runBacktest(aliasConfig, aliasData);
  const b = runBacktest(payload.config, payload.data);
  for (let i = 0; i < 16; i++) {
    const av = a.metricsList[i].value, bv = b.metricsList[i].value;
    if (typeof av === 'number' && typeof bv === 'number') close(av, bv, 1e-12);
    else assert.equal(av, bv);
  }
  assert.equal(a.execution.activeFieldMapping.data.closePrices, 'close');
  assert.equal(a.execution.activeFieldMapping.data.signal, 'standardized_signal');
  assert.equal(a.execution.activeFieldMapping.data.availableAt, 'available_at');
  assert.equal(a.execution.activeFieldMapping.data.decisionTimes, 'decision_at');
  assert.ok(a.execution.activeFieldMapping.config.regime === 'trading');
  // Reconfirmed business rules (explicit per-ID list) can make productionReady true
  const confirmedCfg = { ...payload.config, evaluation: { ...payload.config.evaluation, confirmedBusinessRules: b.confirmationRequired } };
  const c = runBacktest(confirmedCfg, payload.data);
  assert.equal(c.productionReady, true);
  assert.deepEqual(c.unresolvedConfirmations, []);
  // requireConfirmed rejects unconfirmed explicitly
  assert.throws(() => runBacktest({ ...payload.config, evaluation: { ...payload.config.evaluation, requireConfirmed: true } }, payload.data),
    (e) => e.code === 'E_UNCONFIRMED_BUSINESS_RULE');
  // Determinism + run record
  const d1 = runBacktest(payload.config, payload.data);
  const d2 = runBacktest(payload.config, payload.data);
  assert.deepEqual(d1, d2);
  assert.equal(d1.compiled.astHash, d2.compiled.astHash);
  assert.ok(/^[0-9a-f]{64}$/.test(d1.runRecord.astHash));
  assert.ok(/^[0-9a-f]{64}$/.test(d1.runRecord.inputDataHash));
  assert.ok(d1.runRecord.runtime.node.startsWith('v'));
  assert.equal(d1.runRecord.mathjsVersion, '15.3.0');
  // CSE: same values with/without CSE, actual cache hits > 0 with CSE and 0 disabled
  const compCse = compileBacktestConfig(payload.config, { data: payload.data });
  const compNoCse = compileBacktestConfig({ ...payload.config, disableCSE: true }, { data: payload.data });
  const rCse = executeBacktest(compCse, payload.data);
  const rNoCse = executeBacktest(compNoCse, payload.data);
  assert.ok(rCse.execution.cseCache.hits > 0);
  assert.equal(rNoCse.execution.cseCache.hits, 0);
  assert.ok(rCse.execution.cseCache.sharedNodes > 0 && rNoCse.execution.cseCache.sharedNodes === 0);
  for (let i = 0; i < 16; i++) {
    const a1 = rCse.metricsList[i].value, a2 = rNoCse.metricsList[i].value;
    if (typeof a1 === 'number' && typeof a2 === 'number') close(a1, a2, 1e-12);
    else assert.equal(a1, a2);
  }
  // Batch independent caches
  const batch = runBacktestBatch([payload.config, { ...payload.config, regime: { ...payload.config.regime, cost: { type: 'PROPORTIONAL', rate: 0.001 } } }], payload.data);
  assert.equal(batch.length, 2);
  assert.ok(batch[0].result.execution.cseCache.sharedNodes > 0);
  assert.ok(batch.every(x => x.result.ok));
  // CLI backtest interface
  const cliOut = execFileSync(process.execPath, [path.join(root, 'oplib/bin/quant-opl.mjs'), 'backtest', '--input', path.join(root, 'examples/backtest_sample.json')], { encoding: 'utf8' });
  const cliRes = JSON.parse(cliOut);
  assert.equal(cliRes.N, 9);
  close(cliRes.metrics.sharpe_ratio.value, 12.353297203423244);
}
console.log('backtest_integration: PASS');
