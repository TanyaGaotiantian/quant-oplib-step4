import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  METRICS, METRIC_TEMPLATES, TRADING_SYSTEMS, BENCHMARKS, AMBIGUITIES,
  REQUIRED_REGISTRATION_FIELDS, dumpDefinitions, validateBacktestConfig, compileBacktestConfig,
} from '../src/backtest/index.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');

// 1) 16 metrics registered in fixed order and names.
const expectedNames = ['夏普','非零占比','信号平均持续期','时间戳可得性','平均持仓周期（含空仓段）','平均持仓周期（仅有仓位段）','持仓占比','开仓次数','平均开仓频率','年化换手率','超额收益','年化收益','夏普比率','基准夏普比率','最大回撤','胜率'];
assert.equal(METRICS.length, 16);
assert.deepEqual(METRICS.map(m => m.name), expectedNames);
assert.deepEqual(METRICS.map(m => m.order), Array.from({length:16},(_,i)=>i+1));

// 2) Same math definition reuses same AST template.
const byId = Object.fromEntries(METRICS.map(m => [m.id, m]));
assert.equal(byId.signal_sharpe.templateId, 'SHARPE');
assert.equal(byId.sharpe_ratio.templateId, 'SHARPE');
assert.equal(byId.benchmark_sharpe.templateId, 'SHARPE');
assert.equal(byId.nonzero_ratio.templateId, 'NONZERO_RATIO');
assert.equal(byId.holding_ratio.templateId, 'NONZERO_RATIO');
assert.equal(byId.signal_mean_duration.templateId, 'MEAN_RUN_LENGTH');
assert.equal(byId.avg_holding_all.templateId, 'MEAN_RUN_LENGTH');
assert.equal(byId.avg_holding_hold.templateId, 'MEAN_RUN_LENGTH');

// 3) Required structured fields non-empty for all registrations.
function checkFields(kind, item) {
  for (const f of REQUIRED_REGISTRATION_FIELDS) {
    assert.ok(item[f] !== undefined && item[f] !== null && item[f] !== '', `${kind} ${item.id ?? item.type} missing ${f}`);
  }
}
for (const m of METRICS) checkFields('metric', m);
for (const [mod, info] of Object.entries(TRADING_SYSTEMS)) {
  for (const r of Object.values(info.regimes)) checkFields(`trading.${mod}`, r);
}
for (const b of Object.values(BENCHMARKS)) checkFields('benchmark', b);
assert.equal(Object.keys(TRADING_SYSTEMS).length, 6);
assert.equal(Object.keys(BENCHMARKS).length, 5);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.position.regimes), ['LONG_ONLY','LONG_SHORT','CONTINUOUS']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.execution.regimes), ['SAME_CLOSE','NEXT_CLOSE','NEXT_OPEN']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.rebalance.regimes), ['DAILY','WEEKLY','MONTHLY']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.cost.regimes), ['ZERO_COST','PROPORTIONAL','ASYMMETRIC']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.cash.regimes), ['ZERO_RETURN','INTEREST_RETURN']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.end.regimes), ['MARK_TO_MARKET','FORCE_CLOSE']);

// 4) Templates are executable ASTs with base/control declarations.
for (const t of Object.values(METRIC_TEMPLATES)) {
  assert.equal(t.ast.type !== undefined, true, t.id);
  assert.ok(t.baseNodesUsed.length > 0, t.id);
  assert.ok(t.controlNodesUsed.length > 0, t.id);
  assert.ok(t.expansionRule && t.expansionRule.length > 10, t.id);
}

// 5) Generated machine-readable definitions and handbook match source library.
const defs = dumpDefinitions();
const disk = JSON.parse(fs.readFileSync(path.join(root, 'docs/backtest_definitions.json'), 'utf8'));
assert.deepEqual(disk, defs);
const handbook = fs.readFileSync(path.join(root, 'docs/12_回测模块算子手册.md'), 'utf8');
for (const m of METRICS) assert.ok(handbook.includes(m.name), `handbook missing ${m.name}`);
for (const a of AMBIGUITIES) assert.ok(handbook.includes(a.id), `handbook missing ambiguity ${a.id}`);

// 6) Compiler expansion produces only base calls/operators/controls and CSE.
const baseConfig = {
  id: 'def-test',
  regime: { position: 'LONG_ONLY', execution: 'SAME_CLOSE', rebalance: 'DAILY', cost: 'ZERO_COST', cash: 'ZERO_RETURN', end: 'MARK_TO_MARKET' },
  benchmark: { type: 'BUY_AND_HOLD' },
  evaluation: { A: 252, riskFree: 0 },
  metrics: 'all',
};
const data = {
  closePrices: [100,101,102,101,103,104,103,105,106,107,108],
  signal: [1,0,1,1,0,1,0,1,1,1,0],
  dates: Array.from({length:11},(_,i)=>`2024-01-${String(i+1).padStart(2,'0')}`),
  availableAt: Array.from({length:11},(_,i)=>`2024-01-${String(i+1).padStart(2,'0')}`),
  decisionTimes: Array.from({length:11},(_,i)=>`2024-01-${String(i+1).padStart(2,'0')}`),
};
const compiled = compileBacktestConfig(baseConfig, { data });
const allowedTypes = new Set(['const','symbol','operator','call','control','ref']);
const allowedBaseOps = new Set(['+','-','*','/','^','<','<=','>','>=','==','!=','and','or','not','if']);
function walk(node) {
  if (!node || typeof node !== 'object') return;
  if (Array.isArray(node)) { node.forEach(walk); return; }
  if (node.type === undefined) { Object.values(node).forEach(walk); return; }
  assert.ok(allowedTypes.has(node.type), `bad AST node type ${node.type}`);
  assert.notEqual(node.type, 'slot');
  if (node.type === 'operator') assert.ok(allowedBaseOps.has(node.op), `bad operator ${node.op}`);
  if (node.type === 'call') assert.ok(['sqrt','pow'].includes(node.name) || node.name.length > 0);
  if (Array.isArray(node.args)) node.args.forEach(walk);
  if (node.params) Object.values(node.params).forEach(walk);
}
walk(compiled.compiledAst);
assert.ok(compiled.expansionEvidence.structuredControlNodes.series_mean >= 1);
assert.ok(compiled.expansionEvidence.baseNodes.calls.sqrt >= 1);
assert.ok(compiled.expansionEvidence.baseNodes.refs >= 1, 'CSE should produce shared refs for repeated Sharpe terms');
assert.ok(compiled.cse.sharedCount >= 1);
assert.equal(compiled.expansionEvidence.reusedTemplates.sharpe_ratio, 'SHARPE');
// Repeated subexpression e = returns - riskFree is shared via ref.
const sharpeAst = compiled.metricAsts.sharpe_ratio;
assert.ok(JSON.stringify(sharpeAst).includes('"ref"'));

// 7) Validation errors are explicit.
assert.throws(() => validateBacktestConfig({ ...baseConfig, metrics: ['nope'] }), /unknown metric/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, position: 'BAD' } }), /unknown position regime/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, evaluation: {} }), /evaluation\.A/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, benchmark: { type: 'FIXED_WEIGHT', weights: [0.6, 0.6] } }), /sum to 1/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, execution: 'NEXT_OPEN', cash: { type: 'INTEREST_RETURN', annualRate: 0.02 } } }), /unconfirmed/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, benchmark: { type: 'UNKNOWN' } }), /unknown benchmark/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, cost: { type: 'PROPORTIONAL' } } }), /rate/);
assert.doesNotThrow(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, rebalance: 'WEEKLY' }, benchmark: 'BUY_AND_HOLD' }));

console.log('backtest_definitions: PASS');
