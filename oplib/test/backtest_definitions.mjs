import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import {
  METRICS, METRIC_TEMPLATES, TRADING_SYSTEMS, BENCHMARKS, AMBIGUITIES,
  REQUIRED_REGISTRATION_FIELDS, STRUCTURED_CONTROL_NODES, DEFINITION_LIBRARY_VERSION, AST_SCHEMA_VERSION,
  dumpDefinitions, validateBacktestConfig, compileBacktestConfig,
  BACKTEST_CONFIG_SCHEMA, BACKTEST_SCHEMA_VERSION, DATA_FIELD_ALIASES,
  evaluateAst, cst, sym, op, ctrl,
} from '../src/backtest/index.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');

// 1) Fixed 16 metrics IDs and order exactly as required.
const expected = [
  ['signal_sharpe','夏普'],['nonzero_ratio','非零占比'],['signal_mean_duration','信号平均持续期'],
  ['time_availability','时间戳可得性'],['avg_holding_all','平均持仓周期（含空仓段）'],
  ['avg_holding_hold','平均持仓周期（仅有仓位段）'],['holding_ratio','持仓占比'],
  ['open_count','开仓次数'],['open_frequency','平均开仓频率'],['annual_turnover','年化换手率'],
  ['excess_return','超额收益'],['annual_return','年化收益'],['sharpe_ratio','夏普比率'],
  ['benchmark_sharpe','基准夏普比率'],['max_drawdown','最大回撤'],['win_rate','胜率'],
];
assert.equal(METRICS.length, 16);
assert.deepEqual(METRICS.map(m => [m.id, m.name]), expected);
assert.deepEqual(METRICS.map(m => m.order), Array.from({ length: 16 }, (_, i) => i + 1));

// 2) Same math definition reuses same AST template; win rate variants are explicit.
const byId = Object.fromEntries(METRICS.map(m => [m.id, m]));
for (const id of ['signal_sharpe','sharpe_ratio','benchmark_sharpe']) assert.equal(byId[id].templateId, 'SHARPE');
for (const id of ['nonzero_ratio','holding_ratio']) assert.equal(byId[id].templateId, 'NONZERO_RATIO');
for (const id of ['signal_mean_duration','avg_holding_all','avg_holding_hold']) assert.equal(byId[id].templateId, 'MEAN_RUN_LENGTH');
assert.deepEqual(Object.keys(METRIC_TEMPLATES.WIN_RATIO.variants), ['HOLDING_PERIOD','ALL_PERIOD','TRADE_LEVEL']);

// 3) Required structured fields present non-empty for every registered item and ambiguity table complete.
for (const m of METRICS) for (const f of REQUIRED_REGISTRATION_FIELDS) assert.ok(m[f] !== undefined && m[f] !== null && m[f] !== '', `metric ${m.id} missing ${f}`);
for (const [mod, info] of Object.entries(TRADING_SYSTEMS)) for (const r of Object.values(info.regimes)) {
  for (const f of REQUIRED_REGISTRATION_FIELDS) assert.ok(r[f] !== undefined && r[f] !== null && r[f] !== '', `trading ${mod}/${r.id} missing ${f}`);
}
for (const b of Object.values(BENCHMARKS)) for (const f of REQUIRED_REGISTRATION_FIELDS) assert.ok(b[f] !== undefined && b[f] !== null && b[f] !== '', `benchmark ${b.id} missing ${f}`);
for (const a of AMBIGUITIES) for (const f of ['id','topic','sourceConflict','options','impact','affectedFilesAndMetrics','defaultChoice','requiresConfirmation']) {
  assert.ok(a[f] !== undefined && a[f] !== null && a[f] !== '', `ambiguity ${a.id} missing ${f}`);
}
assert.equal(Object.keys(TRADING_SYSTEMS).length, 6);
assert.equal(Object.keys(BENCHMARKS).length, 5);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.position.regimes), ['LONG_ONLY','LONG_SHORT','CONTINUOUS']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.execution.regimes), ['SAME_CLOSE','NEXT_CLOSE','NEXT_OPEN']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.rebalance.regimes), ['DAILY','WEEKLY','MONTHLY']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.cost.regimes), ['ZERO_COST','PROPORTIONAL','ASYMMETRIC']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.cash.regimes), ['ZERO_RETURN','INTEREST_RETURN']);
assert.deepEqual(Object.keys(TRADING_SYSTEMS.end.regimes), ['MARK_TO_MARKET','FORCE_CLOSE']);
assert.deepEqual(STRUCTURED_CONTROL_NODES.map(n => n.id), ['ASOF_ALIGN','EXECUTION_ALIGN','REBALANCE_MASK','RUN_LENGTH','STATE_TRANSITION','SCAN','TRADE_GROUP','FILTER']);

// 4) Templates are executable ASTs and hidden business controls are decomposed.
for (const t of Object.values(METRIC_TEMPLATES)) {
  assert.ok(t.ast && t.ast.type, t.id);
  assert.ok(t.baseNodesUsed.length > 0 && t.controlNodesUsed.length > 0 && t.expansionRule.length > 10, t.id);
}
assert.ok(!METRIC_TEMPLATES.SHARPE.controlNodesUsed.includes('series_sample_std'));
assert.ok(METRIC_TEMPLATES.MAX_DRAWDOWN.controlNodesUsed.includes('cummax'));
assert.ok(METRIC_TEMPLATES.MAX_DRAWDOWN.controlNodesUsed.includes('series_max'));
assert.ok(METRIC_TEMPLATES.MEAN_RUN_LENGTH.controlNodesUsed.includes('RUN_LENGTH'));
assert.ok(METRIC_TEMPLATES.OPEN_COUNT.controlNodesUsed.includes('STATE_TRANSITION'));

// 5) Schema version/field mapping fixed tables and missing-field list (does not guess).
assert.equal(BACKTEST_SCHEMA_VERSION, '1.0.0');
assert.equal(DEFINITION_LIBRARY_VERSION, dumpDefinitions().definitionLibraryVersion);
assert.ok(BACKTEST_CONFIG_SCHEMA.properties.regime.modules.position.includes('LONG_ONLY'));
assert.ok(DATA_FIELD_ALIASES.availableAt.includes('available_at'));
assert.ok(DATA_FIELD_ALIASES.decisionTimes.includes('decision_at'));
assert.throws(() => validateBacktestConfig({ regime: { position: 'LONG_ONLY' }, evaluation: {} }),
  (e) => e.code === 'E_BAD_CONFIG' && Array.isArray(e.detail?.missingFields)
    && e.detail.missingFields.includes('regime.execution') && e.detail.missingFields.includes('evaluation.A'));

// 6) Generated docs exist and match single source (checker script).
const defs = dumpDefinitions();
const disk = JSON.parse(fs.readFileSync(path.join(root, 'docs/backtest_definitions.json'), 'utf8'));
assert.deepEqual(disk, defs);
const handbook = fs.readFileSync(path.join(root, 'docs/12_回测模块算子手册.md'), 'utf8');
for (const m of METRICS) assert.ok(handbook.includes(m.name) && handbook.includes(m.id), `handbook missing ${m.id}`);
for (const a of AMBIGUITIES) assert.ok(handbook.includes(a.id), `handbook missing ${a.id}`);
for (const n of STRUCTURED_CONTROL_NODES) assert.ok(handbook.includes(n.id), `handbook missing ${n.id}`);
execFileSync(process.execPath, [path.join(root, 'oplib/scripts/generate-backtest-definitions.mjs'), '--check'], { stdio: 'pipe' });

// 7) Compiler expansion produces only allowed nodes; no hidden business controls; named controls present; CSE refs exist.
const baseConfig = {
  id: 'def-test',
  regime: { position: 'LONG_ONLY', execution: 'SAME_CLOSE', rebalance: 'DAILY', cost: 'ZERO_COST', cash: 'ZERO_RETURN', end: 'MARK_TO_MARKET' },
  benchmark: { type: 'BUY_AND_HOLD' },
  evaluation: { A: 252, riskFree: 0 },
  metrics: 'all',
};
const dates = Array.from({ length: 11 }, (_, i) => `2024-01-${String(i + 1).padStart(2, '0')}`);
const data = { closePrices: [100,101,102,101,103,104,103,105,106,107,108], signal: [1,0,1,1,0,1,0,1,1,1,0], dates, availableAt: dates, decisionTimes: dates };
const compiled = compileBacktestConfig(baseConfig, { data });
const allowedTypes = new Set(['const','symbol','operator','call','control','ref']);
const allowedBaseOps = new Set(['+','-','*','/','^','<','<=','>','>=','==','!=','and','or','not','if']);
function walk(node) {
  if (!node || typeof node !== 'object') return;
  if (Array.isArray(node)) { node.forEach(walk); return; }
  if (node.type === undefined) { Object.values(node).forEach(walk); return; }
  assert.ok(allowedTypes.has(node.type), `bad AST node type ${node.type}`);
  if (node.type === 'operator') assert.ok(allowedBaseOps.has(node.op), `bad op ${node.op}`);
  if (Array.isArray(node.args)) node.args.forEach(walk);
  if (node.params) Object.values(node.params).forEach(walk);
}
walk(compiled.compiledAst);
assert.equal(compiled.expansionEvidence.hiddenBusinessControlsUsed.length, 0);
const astJson = JSON.stringify(compiled.compiledAst);
for (const hidden of ['series_sample_std','win_ratio','compound_nav','compound_final','fixed_weight_returns','initial_portfolio_returns','simulate_trading']) {
  assert.ok(!astJson.includes(`"${hidden}"`), `production AST still contains hidden business control ${hidden}`);
}
for (const requiredNode of ['PIPELINE','ASOF_ALIGN','EXECUTION_ALIGN','REBALANCE_MASK','SCAN','STATE_TRANSITION','TRADE_GROUP','FIELD','END_REGIME']) {
  assert.ok(compiled.expansionEvidence.structuredControlNodes[requiredNode] >= 1, `missing ${requiredNode}`);
}
assert.ok(compiled.expansionEvidence.baseNodes.calls.sqrt >= 1);
assert.ok(compiled.expansionEvidence.baseNodes.calls.pow >= 1);
assert.ok(compiled.expansionEvidence.baseNodes.refs >= 1, 'CSE should create shared refs');
assert.ok(JSON.stringify(compiled.metricAsts.sharpe_ratio).includes('"ref"'));
assert.ok(compiled.timeDependencies.derivedFromAst === true && compiled.timeDependencies.causalAll === true);
assert.check = true;

// 8) Validation errors explicit; no broad allowUnconfirmed bypass.
assert.throws(() => validateBacktestConfig({ ...baseConfig, metrics: ['nope'] }), /unknown metric/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, position: 'BAD' } }), /unknown position regime/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, evaluation: {} }), /evaluation\.A/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, benchmark: { type: 'FIXED_WEIGHT', weights: [0.6, 0.6] } }), /sum to 1/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, execution: 'NEXT_OPEN', cash: { type: 'INTEREST_RETURN', annualRate: 0.02 } } }), /U02|U05/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, evaluation: { A: 252, allowUnconfirmedCombos: true } }), /allowUnconfirmedCombos/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, benchmark: { type: 'UNKNOWN' } }), /unknown benchmark/);
assert.throws(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, cost: { type: 'PROPORTIONAL' } } }), /rate/);
assert.doesNotThrow(() => validateBacktestConfig({ ...baseConfig, regime: { ...baseConfig.regime, rebalance: 'WEEKLY' } }));

// 9) Named structured control nodes execute directly as AST.
{
  const aligned = evaluateAst(ctrl('ASOF_ALIGN', [cst([10,20,30]), cst(['2024-01-01','2024-01-03','2024-01-05']), cst(['2024-01-02','2024-01-03','2024-01-04','2024-01-06'])]), {});
  assert.deepEqual(aligned, [10,20,20,30]);
  const scanAst = ctrl('SCAN', [cst([1,2,3])], { inputNames:['v'], stateNames:['sum'], initState:{sum:0}, updateOrder:['sum'], update:{ sum: op('+', sym('prev_sum'), sym('x_v')) }, outputs:['sum'] });
  assert.deepEqual(evaluateAst(scanAst, {}).sum, [1,3,6]);
  const pos = [0,1,1,0,-1,-1,0,1];
  assert.deepEqual(evaluateAst(ctrl('STATE_TRANSITION', [cst(pos)], {event:'open'}), {}), [0,1,0,0,1,0,0,1]);
  assert.deepEqual(evaluateAst(ctrl('STATE_TRANSITION', [cst(pos)], {event:'close'}), {}), [0,0,0,1,0,0,1,0]);
  assert.deepEqual(evaluateAst(ctrl('STATE_TRANSITION', [cst([1,-1,1,1])], {event:'reverse'}), {}), [0,1,1,0]);
  const groups = evaluateAst(ctrl('TRADE_GROUP', [cst(pos)]), {});
  assert.equal(groups.length, 3);
  assert.deepEqual(evaluateAst(ctrl('FILTER', [cst([10,20,30,40]), cst([1,0,1,0])]), {}), [10,30]);
  assert.deepEqual(evaluateAst(ctrl('RUN_LENGTH', [cst([0,1,1,0,1])], {includeZero:false}), {}), [2,1]);
  assert.deepEqual(evaluateAst(ctrl('REBALANCE_MASK', [cst(['2024-01-01','2024-01-02','2024-01-08','2024-01-09']), cst([1,1,1,1])], {mode:'WEEKLY'}), {}), [1,0,1,0]);
}
console.log('backtest_definitions: PASS');
