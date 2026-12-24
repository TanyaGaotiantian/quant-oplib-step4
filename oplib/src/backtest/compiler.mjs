// Unified backtest compiler and deterministic runner.
// Pipeline: validate config -> regime compatibility -> select subtrees ->
// bind params -> expand to base calls/structured controls -> time dependency
// check -> existing stable kernel rewrite pass -> safe CSE -> execute AST.

import { createHash } from 'node:crypto';
import { OplibError } from '../errors.mjs';
import { OPS, resolveOperator } from '../ops/registry.mjs';
import {
  TRADING_SYSTEMS, BENCHMARKS, METRICS, METRIC_BY_ID, METRIC_TEMPLATES, AMBIGUITIES,
  STRUCTURED_CONTROL_NODES, DEFINITION_LIBRARY_VERSION, AST_SCHEMA_VERSION,
  REQUIRED_REGISTRATION_FIELDS, bindTemplate, bindAstSlots, navScanNode,
  cst, sym, op, call, ctrl, dumpDefinitions,
} from './definitions.mjs';
import {
  BACKTEST_SCHEMA_VERSION, BACKTEST_CONFIG_SCHEMA, normalizeConfigFieldAliases,
  normalizeDataFieldAliases,
} from './schema.mjs';
import { evalNode, evaluateAst, evalControl } from './engine.mjs';

const ALLOWED_OPERATORS = new Set(['+', '-', '*', '/', '^', '<', '<=', '>', '>=', '==', '!=', 'and', 'or', 'not', 'if']);
const ALLOWED_CONTROLS = new Set([
  'series_mean', 'series_length', 'series_sum_abs', 'series_sum', 'series_max', 'cummax', 'series_last',
  'run_length', 'run_lengths', 'availability', 'price_returns', 'matrix_column', 'coalesce',
  // named structured control nodes required by the review specification
  'asof_align', 'execution_align', 'rebalance_mask', 'state_transition', 'scan', 'trade_group', 'filter',
  'field', 'end_regime', 'assemble_trading', 'pipeline',
]);
// Public structured-control node registry (uppercase IDs match the specification table).
const CONTROL_NODE_NAMES = [
  'ASOF_ALIGN', 'EXECUTION_ALIGN', 'REBALANCE_MASK', 'RUN_LENGTH', 'STATE_TRANSITION', 'SCAN', 'TRADE_GROUP', 'FILTER',
  'PIPELINE', 'END_REGIME', 'ASSEMBLE_TRADING', 'FIELD', 'PRICE_RETURNS', 'MATRIX_COLUMN', 'COALESCE',
  'SERIES_LENGTH', 'SERIES_SUM', 'SERIES_SUM_ABS', 'SERIES_MAX', 'CUMMAX', 'SERIES_LAST', 'AVAILABILITY',
];

function err(code, message, detail = null) { throw new OplibError(code, message, detail); }

export function resolveMetricId(x) {
  if (typeof x === 'number') return METRICS.find(m => m.order === x)?.id ?? null;
  if (typeof x !== 'string') return null;
  if (METRIC_BY_ID.has(x)) return x;
  const byName = METRICS.find(m => m.name === x);
  if (byName) return byName.id;
  const aliases = { sharpe: 'signal_sharpe', signal_sharpe: 'signal_sharpe', sharpe_ratio: 'sharpe_ratio', '夏普': 'signal_sharpe' };
  return aliases[x] ?? null;
}

function getModuleRegime(regimeCfg, moduleName) {
  const mod = TRADING_SYSTEMS[moduleName];
  const raw = regimeCfg?.[moduleName];
  if (raw === undefined || raw === null) err('E_BAD_CONFIG', `regime.${moduleName} is required`);
  let id, params = {};
  if (typeof raw === 'string') id = raw;
  else if (typeof raw === 'object') {
    id = raw.type ?? raw.id ?? raw.regime ?? raw.mode ?? raw.name;
    params = { ...raw };
  } else err('E_BAD_CONFIG', `regime.${moduleName} must be a string or object`);
  if (!id || !mod.regimes[id]) err('E_BAD_CONFIG', `unknown ${moduleName} regime "${id}"`, { allowed: Object.keys(mod.regimes) });
  return { id, def: mod.regimes[id], params };
}

function normalizeEvaluation(config, ctx) {
  const evaluation = config.evaluation ?? {};
  if (typeof evaluation !== 'object' || evaluation === null || Array.isArray(evaluation)) {
    ctx.addInvalid('evaluation', 'must be an object');
    return { A: NaN, rfType: 'PER_PERIOD', rfRate: 0, rfSeries: null, winRateMode: 'HOLDING_PERIOD', requireTimestamps: false, strictAvailability: false, signalInput: 'signal', confirmedBusinessRules: [], requireConfirmed: false };
  }
  let A = evaluation.A;
  if (A === undefined || A === null) ctx.addMissing('evaluation.A', 'annualization factor A is required from Step-1');
  else if (typeof A !== 'number' || !Number.isFinite(A) || A <= 0) ctx.addInvalid('evaluation.A', 'must be a finite number > 0');
  let rf = evaluation.riskFree;
  let rfType = 'PER_PERIOD', rfRate = 0, rfSeries = null;
  if (rf === undefined || rf === null) { rfRate = 0; }
  else if (typeof rf === 'number') {
    if (!Number.isFinite(rf)) ctx.addInvalid('evaluation.riskFree', 'must be finite');
    else rfRate = rf;
  } else if (typeof rf === 'object') {
    const t = rf.type ?? 'PER_PERIOD';
    if (t === 'PER_PERIOD') {
      if (Array.isArray(rf.series)) rfSeries = rf.series.slice();
      else if (typeof rf.rate === 'number' && Number.isFinite(rf.rate)) rfRate = rf.rate;
      else ctx.addInvalid('evaluation.riskFree', 'PER_PERIOD riskFree requires rate or series');
    } else if (t === 'ANNUAL_EFFECTIVE') {
      if (typeof rf.rate === 'number' && Number.isFinite(rf.rate)) {
        if (rf.rate <= -1) ctx.addInvalid('evaluation.riskFree.rate', 'ANNUAL_EFFECTIVE rate must be > -1');
        else rfRate = Math.pow(1 + rf.rate, 1 / (typeof A === 'number' && A > 0 ? A : 1)) - 1;
      } else if (Array.isArray(rf.series)) {
        rfSeries = rf.series.map(r => (typeof r === 'number' && Number.isFinite(r) && r > -1 ? Math.pow(1 + r, 1 / A) - 1 : NaN));
      } else ctx.addInvalid('evaluation.riskFree', 'ANNUAL_EFFECTIVE riskFree requires rate or series');
    } else ctx.addInvalid('evaluation.riskFree.type', `unknown riskFree type "${t}"`);
  } else ctx.addInvalid('evaluation.riskFree', 'must be number or object');
  const winRateMode = evaluation.winRateMode ?? 'HOLDING_PERIOD';
  if (!['HOLDING_PERIOD', 'ALL_PERIOD', 'TRADE_LEVEL'].includes(winRateMode)) ctx.addInvalid('evaluation.winRateMode', `unknown winRateMode "${winRateMode}"`);
  if (evaluation.allowUnconfirmedCombos !== undefined) ctx.addInvalid('evaluation.allowUnconfirmedCombos', 'deprecated broad switch is not permitted; use explicit confirmedBusinessRules IDs after user confirmation');
  const confirmed = Array.isArray(evaluation.confirmedBusinessRules) ? evaluation.confirmedBusinessRules.filter(x => typeof x === 'string') : [];
  return {
    A, rfType, rfRate, rfSeries, winRateMode,
    requireTimestamps: !!(evaluation.requireTimestamps ?? config.requireTimestamps),
    strictAvailability: !!(evaluation.strictAvailability ?? config.strictAvailability),
    signalInput: evaluation.signalInput ?? 'signal',
    confirmedBusinessRules: [...new Set(confirmed)],
    requireConfirmed: evaluation.requireConfirmed === true || config.requireConfirmed === true,
  };
}

function normalizeAndValidateConfig(rawConfig, rawData = null) {
  if (!rawConfig || typeof rawConfig !== 'object' || Array.isArray(rawConfig)) err('E_BAD_CONFIG', 'config must be a JSON object');
  const configAlias = normalizeConfigFieldAliases(rawConfig);
  const config = configAlias.config;
  const dataAlias = rawData ? normalizeDataFieldAliases(rawData) : { data: rawData, mapping: {} };
  const data = dataAlias.data;
  const fieldMapping = { ...configAlias.mapping };
  for (const [k, v] of Object.entries(dataAlias.mapping)) fieldMapping[`data.${k}`] = v;
  const missingFields = [], invalidFields = [], messages = [];
  const ctx = {
    addMissing(field, reason) { missingFields.push(field); invalidFields.push({ field, reason, missing: true }); messages.push(`missing ${field}: ${reason}`); },
    addInvalid(field, reason) { invalidFields.push({ field, reason, missing: false }); messages.push(`invalid ${field}: ${reason}`); },
  };
  const failIfAny = () => {
    if (!messages.length) return;
    throw new OplibError('E_BAD_CONFIG', messages.join('; '), { missingFields, invalidFields, fieldMapping, schemaVersion: BACKTEST_SCHEMA_VERSION });
  };

  const regimeCfg = config.regime;
  const modules = {};
  if (!regimeCfg || typeof regimeCfg !== 'object' || Array.isArray(regimeCfg)) {
    ctx.addMissing('regime', 'trading regime configuration object is required from Step-1');
  } else {
    for (const m of ['position', 'execution', 'rebalance', 'cost', 'cash', 'end']) {
      const raw = regimeCfg[m];
      if (raw === undefined || raw === null) { ctx.addMissing(`regime.${m}`, `${m} regime must be confirmed in Step-1`); continue; }
      try { modules[m] = getModuleRegime(regimeCfg, m); }
      catch (e) { ctx.addInvalid(`regime.${m}`, e.message); }
    }
  }
  if (modules.position) {
    const lev = modules.position.params.leverage;
    if (lev !== undefined && (typeof lev !== 'number' || !Number.isFinite(lev) || lev < 0)) ctx.addInvalid('regime.position.leverage', 'must be finite >= 0');
  }
  if (modules.cost) {
    const costP = modules.cost.params, costMode = modules.cost.id;
    if (costMode === 'PROPORTIONAL') {
      if (typeof costP.rate !== 'number' || !Number.isFinite(costP.rate) || costP.rate < 0 || costP.rate > 1) ctx.addInvalid('regime.cost.rate', 'PROPORTIONAL cost requires rate in [0,1]');
    } else if (costMode === 'ASYMMETRIC') {
      for (const k of ['buyRate', 'sellRate']) {
        if (typeof costP[k] !== 'number' || !Number.isFinite(costP[k]) || costP[k] < 0 || costP[k] > 1) ctx.addInvalid(`regime.cost.${k}`, `ASYMMETRIC cost requires ${k} in [0,1]`);
      }
    }
  }
  if (modules.cash && modules.cash.id === 'INTEREST_RETURN') {
    const cashP = modules.cash.params;
    const hasSeries = Array.isArray(cashP.cashReturns) || Array.isArray(data?.cashReturns);
    const hasRate = typeof cashP.annualRate === 'number' && Number.isFinite(cashP.annualRate) && cashP.annualRate > -1;
    if (!hasSeries && !hasRate) ctx.addInvalid('regime.cash', 'INTEREST_RETURN requires annualRate (> -1) or cashReturns array');
  }
  if (modules.end && modules.end.params.feeRate !== undefined) {
    const fee = modules.end.params.feeRate;
    if (typeof fee !== 'number' || !Number.isFinite(fee) || fee < 0 || fee > 1) ctx.addInvalid('regime.end.feeRate', 'must be in [0,1]');
  }

  // benchmark
  const benchmarkRaw = config.benchmark;
  let benchmark = null;
  if (benchmarkRaw === undefined || benchmarkRaw === null) {
    if (!(data && Array.isArray(data.benchmarkReturns))) ctx.addMissing('benchmark', 'benchmark definition is required from Step-1 (or provide data.benchmarkReturns)');
  } else if (typeof benchmarkRaw === 'string') {
    benchmark = { type: benchmarkRaw };
  } else if (typeof benchmarkRaw === 'object') {
    benchmark = { ...benchmarkRaw, type: benchmarkRaw.type ?? benchmarkRaw.id };
  } else { ctx.addInvalid('benchmark', 'must be string or object'); }
  if (benchmark) {
    if (!benchmark.type) ctx.addInvalid('benchmark.type', 'required');
    else if (!BENCHMARKS[benchmark.type]) ctx.addInvalid('benchmark.type', `unknown benchmark type "${benchmark.type}"`, { allowed: Object.keys(BENCHMARKS) });
    if (benchmark.type === 'FIXED_WEIGHT') {
      if (!Array.isArray(benchmark.weights)) ctx.addInvalid('benchmark.weights', 'FIXED_WEIGHT requires weights array');
      else {
        let sum = 0, ok = true;
        for (const w of benchmark.weights) { if (typeof w !== 'number' || !Number.isFinite(w)) ok = false; else sum += w; }
        if (!ok) ctx.addInvalid('benchmark.weights', 'weights must be finite');
        else if (Math.abs(sum - 1) > 1e-9) ctx.addInvalid('benchmark.weights', `weights must sum to 1 (got ${sum})`);
      }
    }
    if (benchmark.type === 'INITIAL_PORTFOLIO') {
      if (!Array.isArray(benchmark.initialWeights)) ctx.addInvalid('benchmark.initialWeights', 'INITIAL_PORTFOLIO requires initialWeights array');
      else {
        let sum = 0, ok = true;
        for (const w of benchmark.initialWeights) { if (typeof w !== 'number' || !Number.isFinite(w)) ok = false; else sum += w; }
        if (!ok) ctx.addInvalid('benchmark.initialWeights', 'initialWeights must be finite');
        else if (Math.abs(sum - 1) > 1e-9) ctx.addInvalid('benchmark.initialWeights', `initialWeights must sum to 1 (got ${sum})`);
      }
    }
    if (benchmark.type === 'CASH') {
      const hasSeries = Array.isArray(benchmark.cashReturns);
      const hasRate = typeof benchmark.annualRate === 'number' && Number.isFinite(benchmark.annualRate);
      if (!hasSeries && !hasRate) ctx.addInvalid('benchmark.cashReturns', 'CASH benchmark requires cashReturns or annualRate');
    }
  }

  const evaluation = normalizeEvaluation({ ...config, evaluation: config.evaluation }, ctx);

  // metrics
  let metricIds;
  const metricsRaw = config.metrics;
  if (metricsRaw === undefined || metricsRaw === null || metricsRaw === 'all' || metricsRaw === 'ALL') metricIds = METRICS.map(m => m.id);
  else if (Array.isArray(metricsRaw)) {
    metricIds = [];
    for (const x of metricsRaw) {
      const id = resolveMetricId(x);
      if (!id) ctx.addInvalid('metrics', `unknown metric "${x}"`, { allowed: METRICS.map(m => m.id) });
      else metricIds.push(id);
    }
    metricIds = [...new Set(metricIds)];
  } else ctx.addInvalid('metrics', 'must be an array of registered metric IDs or "all"');

  failIfAny();

  // Compatibility checks (explicit incompatible or unconfirmed combinations fail closed).
  const compat = [];
  if (modules.execution.id === 'NEXT_OPEN' && modules.cash.id === 'INTEREST_RETURN') {
    err('E_INCOMPATIBLE_REGIME', 'NEXT_OPEN + INTEREST_RETURN 的隔夜/日内现金收益与成本归属口径尚未实现并确认（U02/U05）；不得通过宽泛开关绕过', { ambiguityIds: ['U02', 'U05'] });
  }
  if (benchmark && benchmark.type === 'CASH' && !Array.isArray(benchmark.cashReturns) && typeof benchmark.annualRate !== 'number') {
    err('E_INCOMPATIBLE_REGIME', 'CASH benchmark must declare its own cashReturns or annualRate');
  }
  compat.push({ check: 'position/execution/rebalance/cost/cash/end regimes recognized', passed: true });
  compat.push({ check: 'parameter contracts for selected regimes', passed: true });
  compat.push({ check: 'benchmark parameter contract', passed: true, benchmark: benchmark?.type ?? null });

  return { config, data, fieldMapping, modules, benchmark, evaluation, metricIds, compat };
}

export function validateBacktestConfig(config, options = {}) {
  const n = normalizeAndValidateConfig(config, options.data ?? null);
  const required = collectRequiredConfirmationIds(n);
  return { ok: true, schemaVersion: BACKTEST_SCHEMA_VERSION, definitionLibraryVersion: DEFINITION_LIBRARY_VERSION,
    astSchemaVersion: AST_SCHEMA_VERSION, ...n, ambiguityIds: required, requiredConfirmationIds: required,
    unresolvedConfirmations: required, ambiguities: AMBIGUITIES.filter(a => required.includes(a.id)) };
}
function collectRequiredConfirmationIds(n) {
  const ids = new Set();
  for (const m of Object.values(n.modules || {})) for (const id of (m.def?.ambiguityIds || [])) ids.add(id);
  for (const id of (n.benchmark ? BENCHMARKS[n.benchmark.type]?.ambiguityIds || [] : [])) ids.add(id);
  for (const mid of n.metricIds || []) for (const id of (METRIC_BY_ID.get(mid)?.ambiguityIds || [])) ids.add(id);
  if (n.evaluation?.rfSeries) ids.add('U05');
  if (n.config?.evaluation?.riskFree && typeof n.config.evaluation.riskFree === 'object') ids.add('U05');
  return [...ids].sort();
}

// ---------- AST passes ----------
function stableStringify(v) {
  if (v === null || typeof v !== 'object') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(stableStringify).join(',') + ']';
  const keys = Object.keys(v).sort();
  return '{' + keys.map(k => JSON.stringify(k) + ':' + stableStringify(v[k])).join(',') + '}';
}

function expandAndValidateAst(node, stats, path = '') {
  if (!node || typeof node !== 'object') err('E_BAD_TREE', `invalid AST node at ${path}`);
  switch (node.type) {
    case 'const': {
      const v = node.value;
      const okConst = (x) => (typeof x === 'number' && Number.isFinite(x)) || typeof x === 'string' || typeof x === 'boolean' || x === null || (Array.isArray(x) && x.every(okConst));
      if (!okConst(v)) err('E_BAD_TREE', `unsupported const value at ${path}`);
      stats.constants++;
      return node;
    }
    case 'symbol': stats.symbols++; return node;
    case 'ref': stats.refs++; return node;
    case 'operator': {
      if (!ALLOWED_OPERATORS.has(node.op)) err('E_FORBIDDEN_OP', `operator "${node.op}" not allowed in backtest AST`);
      stats.operators[node.op] = (stats.operators[node.op] || 0) + 1;
      node.args = node.args.map((a, i) => expandAndValidateAst(a, stats, `${path}.${node.op}[${i}]`));
      return node;
    }
    case 'call': {
      const def = OPS.get(node.name);
      if (!def) err('E_UNKNOWN_FUNCTION', `unknown quant-oplib operator "${node.name}" in backtest AST`);
      const n = node.args.length;
      if (def.minArgs !== null && n < def.minArgs) err('E_ARITY', `${node.name} expects at least ${def.minArgs} args, got ${n}`);
      if (def.maxArgs !== null && n > def.maxArgs) err('E_ARITY', `${node.name} expects at most ${def.maxArgs} args, got ${n}`);
      stats.calls[node.name] = (stats.calls[node.name] || 0) + 1;
      node.args = node.args.map((a, i) => expandAndValidateAst(a, stats, `${path}.call(${node.name})[${i}]`));
      return node;
    }
    case 'control': {
      if (!ALLOWED_CONTROLS.has(String(node.op).toLowerCase())) err('E_FORBIDDEN_OP', `structured control "${node.op}" not registered`);
      stats.controls[node.op] = (stats.controls[node.op] || 0) + 1;
      node.args = (node.args || []).map((a, i) => expandAndValidateAst(a, stats, `${path}.control(${node.op})[${i}]`));
      if (node.params) node.params = expandParams(node.params, stats, path);
      return node;
    }
    default: err('E_BAD_TREE', `unknown backtest AST node type "${node.type}" at ${path}`);
  }
}
function expandParams(params, stats, path) {
  const out = {};
  for (const [k, v] of Object.entries(params)) {
    if (v && typeof v === 'object' && typeof v.type === 'string' && ['const', 'symbol', 'operator', 'call', 'control', 'slot'].includes(v.type)) {
      out[k] = expandAndValidateAst(v, stats, `${path}.params.${k}`);
    } else if (Array.isArray(v)) {
      out[k] = v.map(x => (x && typeof x === 'object' && typeof x.type === 'string' ? expandAndValidateAst(x, stats, `${path}.params.${k}`) : x));
    } else if (v && typeof v === 'object') {
      out[k] = expandParams(v, stats, `${path}.params.${k}`);
    } else out[k] = v;
  }
  return out;
}

// Step 7: call existing stable-kernel rewrite mechanism.  Base power operator is
// lowered to the existing quant-oplib `pow` kernel (real-branch domain guard),
// and every `call` node must resolve to an existing registered kernel.
function stableRewritePass(node, evidence) {
  if (!node || typeof node !== 'object') return node;
  if (Array.isArray(node)) return node.map(n => stableRewritePass(n, evidence));
  if (node.type === 'operator') {
    node.args = node.args.map(a => stableRewritePass(a, evidence));
    if (node.op === '^') {
      evidence.powOperatorsLowered++;
      return { type: 'call', name: 'pow', args: node.args };
    }
    return node;
  }
  if (node.type === 'call') {
    if (!OPS.has(node.name)) err('E_UNKNOWN_FUNCTION', `stable rewrite: unknown kernel ${node.name}`);
    // Reuse registered operator metadata to verify arity and aliases.
    node.args = node.args.map(a => stableRewritePass(a, evidence));
    evidence.kernelCalls.push(node.name);
    return node;
  }
  if (node.type === 'control') {
    node.args = (node.args || []).map(a => stableRewritePass(a, evidence));
    if (node.params) node.params = rewriteParams(node.params, evidence);
    return node;
  }
  return node;
}
function rewriteParams(params, evidence) {
  const out = {};
  for (const [k, v] of Object.entries(params)) {
    if (v && typeof v === 'object' && typeof v.type === 'string') out[k] = stableRewritePass(v, evidence);
    else if (Array.isArray(v)) out[k] = v.map(x => (x && typeof x === 'object' && typeof x.type === 'string' ? stableRewritePass(x, evidence) : x));
    else if (v && typeof v === 'object') out[k] = rewriteParams(v, evidence);
    else out[k] = v;
  }
  return out;
}

// Step 8: safe common-subexpression elimination.  Only pure deterministic
// nodes (operator / call / control) are shared; constants and symbols stay inline
// and stateful side-effecting nodes do not exist in this engine.
const NON_CSE_CONTROLS = new Set(['simulate_trading', 'pipeline', 'scan']);
function csePass(root, cseCtx = null) {
  const ctx = cseCtx ?? { shared: {}, map: new Map(), nextId: 1 };
  const shared = ctx.shared;
  const map = ctx.map;
  function eligible(node) {
    if (!node || typeof node !== 'object') return false;
    if (node.type === 'operator' || node.type === 'call') return true;
    if (node.type === 'control') return !NON_CSE_CONTROLS.has(String(node.op).toLowerCase());
    return false;
  }
  function walk(node) {
    if (!node || typeof node !== 'object') return node;
    if (Array.isArray(node)) return node.map(walk);
    if (node.type === 'operator' || node.type === 'call' || node.type === 'control') {
      node.args = (node.args || []).map(walk);
      if (node.params) node.params = walkParams(node.params);
    }
    if (!eligible(node)) return node;
    const hash = stableStringify(node);
    if (map.has(hash)) return { type: 'ref', id: map.get(hash) };
    const id = `s${ctx.nextId++}`;
    map.set(hash, id);
    shared[id] = node;
    return node;
  }
  function walkParams(params) {
    const out = {};
    for (const [k, v] of Object.entries(params)) {
      if (v && typeof v === 'object' && typeof v.type === 'string') out[k] = walk(v);
      else if (Array.isArray(v)) out[k] = v.map(x => (x && typeof x === 'object' && typeof x.type === 'string' ? walk(x) : x));
      else if (v && typeof v === 'object') out[k] = walkParams(v);
      else out[k] = v;
    }
    return out;
  }
  const ast = walk(root);
  if (cseCtx) return { ast, shared, sharedCount: Object.keys(shared).length };
  return { ast, shared, sharedCount: Object.keys(shared).length };
}

// ---------- Helpers to resolve template bindings ----------
function availableSymbolNames(data, extra = {}) {
  const names = new Set(Object.keys(extra));
  if (data && typeof data === 'object') for (const k of Object.keys(data)) if (data[k] !== undefined) names.add(k);
  return names;
}

function buildBindingValue(binding, config, evalCfg, data) {
  const names = availableSymbolNames(data, {
    riskFreeReturns: true, riskFreeRate: true, riskFreeSeries: true,
    strategyReturns: true, strategyNav: true, benchmarkReturns: true, benchmarkNav: true,
    position: true, signal: true, turnover: true, costSeries: true,
    closePrices: true, price: true, tradeReturns: true, availableAt: true, decisionTimes: true, validMask: true,
  });
  if (binding === undefined) return cst(null);
  if ('const' in binding) return cst(binding.const);
  if ('fromIndicator' in binding) {
    const b = binding.fromIndicator;
    const symbol = (b.candidates || []).find(c => names.has(c)) || b.default || b.candidates?.[0];
    if (!symbol) err('E_BAD_CONFIG', 'fromIndicator binding has no candidate symbol');
    return op('!=', sym(symbol), cst(0));
  }
  if ('config' in binding) {
    const path = binding.config.split('.');
    let cur = config;
    for (const p of path) cur = cur?.[p];
    if (cur === undefined || cur === null) {
      if ('default' in binding) return cst(binding.default);
      err('E_BAD_CONFIG', `missing config value ${binding.config}`);
    }
    return cst(cur);
  }
  if ('symbol' in binding) return sym(binding.symbol);
  if ('candidates' in binding) {
    if (binding.candidates.some(c => ['riskFreeRate', 'riskFreeSeries', 'riskFreeReturns'].includes(c))) return sym('riskFreeReturns');
    if (binding.candidates.includes('benchmarkNav')) return sym('benchmarkNav');
    if (binding.candidates.includes('strategyNav')) return sym('strategyNav');
    if (binding.candidates.includes('benchmarkReturns')) return sym('benchmarkReturns');
    if (binding.candidates.includes('strategyReturns') && binding.candidates.includes('signalReturns')) {
      return names.has('signalReturns') && data?.signalReturns !== undefined ? sym('signalReturns') : sym('strategyReturns');
    }
    if (binding.candidates.includes('strategyReturns')) return sym('strategyReturns');
    if (binding.candidates.includes('tradeReturns')) return sym('tradeReturns');
    const symbol = binding.candidates.find(c => names.has(c)) || binding.default || binding.candidates[0];
    return sym(symbol);
  }
  err('E_BAD_CONFIG', 'unsupported binding descriptor', binding);
}

function bindMetricAst(metric, config, evalCfg, data) {
  const bindings = {};
  for (const [slotName, binding] of Object.entries(metric.binding || {})) {
    bindings[slotName] = buildBindingValue(binding, config, evalCfg, data);
  }
  let variant = null;
  if (metric.id === 'win_rate') {
    variant = evalCfg.winRateMode;
    if (!metric.templateVariants || !metric.templateVariants[variant]) err('E_BAD_CONFIG', `unsupported winRateMode variant ${variant}`);
  }
  return bindTemplate(metric.templateId, bindings, variant);
}

function buildPositionRegimeAst(rawNode, positionModule) {
  const template = positionModule.def.executableTemplate;
  if (!template) err('E_BAD_CONFIG', `position regime ${positionModule.id} has no executable AST template`);
  const lev = typeof positionModule.params.leverage === 'number' && Number.isFinite(positionModule.params.leverage)
    ? positionModule.params.leverage : 1;
  return bindAstSlots(template, { rawTarget: rawNode, leverage: cst(lev) }, `position:${positionModule.id}`);
}

function buildCostRateExpr(costModule) {
  const template = costModule.def.executableTemplate;
  if (!template) err('E_BAD_CONFIG', `cost regime ${costModule.id} has no executable AST template`);
  const p = costModule.params;
  return bindAstSlots(template, {
    rate: cst(p.rate ?? 0),
    buyRate: cst(p.buyRate ?? 0),
    sellRate: cst(p.sellRate ?? 0),
  }, `cost:${costModule.id}`);
}

function buildCashStepAst(cashModule, evalCfg, cashAlignedNode) {
  if (cashModule.id === 'ZERO_RETURN') return cst(0);
  const p = cashModule.params;
  if (Array.isArray(p.cashReturns)) return cst(p.cashReturns);
  if (typeof p.annualRate === 'number') {
    const template = cashModule.def.executableTemplate;
    const formula = bindAstSlots(template, { annualRate: cst(p.annualRate), A: cst(evalCfg.A) }, 'cash:INTEREST_RETURN');
    return ctrl('coalesce', [cashAlignedNode, formula], {});
  }
  return cashAlignedNode;
}

function buildTradingAst(config, data, n, modules) {
  const steps = [];
  const stepNames = [];
  const add = (name, ast) => { stepNames.push(name); steps.push(ast); };
  const asof = (source) => ctrl('ASOF_ALIGN', [sym(source), sym('availableAt'), sym('decisionTimes')], { source });

  // 1) point-in-time as-of alignment for raw inputs
  add('signal_asof', asof('signal'));
  add('close_asof', asof('closePriceSource'));
  add('open_asof', asof('openPrices'));
  add('returns_asof', asof('assetReturns'));
  add('cash_asof', asof('cashReturns'));

  // 2) rebalance mask + hold-target recurrence (SCAN with explicit update order)
  add('rebalance_mask', ctrl('REBALANCE_MASK', [sym('dates'), sym('signal_asof')], { mode: modules.rebalance.id }));
  add('target_held', ctrl('SCAN', [sym('signal_asof'), sym('rebalance_mask')], {
    inputNames: ['signal', 'mask'],
    lengthInput: 0,
    initState: { held: 0 },
    stateNames: ['held'],
    update: { held: op('if', op('!=', sym('x_mask'), cst(0)), sym('x_signal'), sym('prev_held')) },
    updateOrder: ['held'],
    outputs: ['held'],
    abortRule: 'missing signal propagates NaN; no silent backfill',
    stopOnNonFinite: false,
  }));
  add('target_scheduled', ctrl('FIELD', [sym('target_held'), cst('held')]));

  // 3) position regime as explicit base-function subtree from definition template
  add('target_regime', buildPositionRegimeAst(sym('target_scheduled'), modules.position));

  // 4) execution alignment + return price mapping
  add('execution', ctrl('EXECUTION_ALIGN', [
    sym('target_regime'), sym('close_asof'), sym('open_asof'), sym('returns_asof'),
  ], { mode: modules.execution.id }));

  // 5) cash return explicit expression subtree
  add('cash', buildCashStepAst(modules.cash, n.evaluation, sym('cash_asof')));

  // 6) portfolio/cost/cash/end recurrence via generic SCAN
  const execution = modules.execution.id;
  const costExpr = buildCostRateExpr(modules.cost);
  const initState = { position: 0, turnover: 0, cost_rate: 0, gross: 0, nav: 1, ret: 0 };
  const update = {};
  let scanArgs, scanInputNames;
  if (execution === 'NEXT_OPEN') {
    scanArgs = [
      ctrl('FIELD', [sym('execution'), cst('position')]),
      ctrl('FIELD', [sym('execution'), cst('overnightReturns')]),
      ctrl('FIELD', [sym('execution'), cst('intradayReturns')]),
    ];
    scanInputNames = ['w', 'r_on', 'r_id'];
    update.position = sym('x_w');
    update.turnover = call('abs', [op('-', sym('cur_position'), sym('prev_position'))]);
    update.cost_rate = costExpr;
    const onFactor = op('+', cst(1), op('*', sym('prev_position'), sym('x_r_on')));
    const idFactor = op('+', cst(1), op('*', sym('cur_position'), sym('x_r_id')));
    update.gross = op('-', op('*', onFactor, idFactor), cst(1));
    update.nav = op('*',
      op('*', op('*', sym('prev_nav'), onFactor), op('-', cst(1), sym('cur_cost_rate'))),
      idFactor);
    update.ret = op('-', op('/', sym('cur_nav'), sym('prev_nav')), cst(1));
  } else {
    scanArgs = [
      ctrl('FIELD', [sym('execution'), cst('position')]),
      ctrl('FIELD', [sym('execution'), cst('periodReturns')]),
      sym('cash'),
    ];
    scanInputNames = ['w', 'r', 'q'];
    update.position = sym('x_w');
    update.turnover = call('abs', [op('-', sym('cur_position'), sym('prev_position'))]);
    update.cost_rate = costExpr;
    update.gross = op('+',
      op('*', sym('cur_position'), sym('x_r')),
      op('*', op('-', cst(1), sym('cur_position')), sym('x_q')));
    update.nav = op('*',
      op('*', sym('prev_nav'), op('-', cst(1), sym('cur_cost_rate'))),
      op('+', cst(1), sym('cur_gross')));
    update.ret = op('-', op('/', sym('cur_nav'), sym('prev_nav')), cst(1));
  }
  add('portfolio', ctrl('SCAN', scanArgs, {
    inputNames: scanInputNames,
    lengthInput: 0,
    initState,
    stateNames: ['position', 'turnover', 'cost_rate', 'gross', 'nav', 'ret'],
    update,
    updateOrder: ['position', 'turnover', 'cost_rate', 'gross', 'nav', 'ret'],
    outputs: ['position', 'turnover', 'cost_rate', 'gross', 'nav', 'ret'],
    abortRule: 'non-finite state propagates NaN; no silent fill/recovery',
    stopOnNonFinite: false,
  }));

  // 7) end regime, state transitions, complete trade grouping and output assembly
  const costParams = { mode: modules.cost.id };
  if (modules.cost.id === 'PROPORTIONAL') costParams.rate = modules.cost.params.rate;
  if (modules.cost.id === 'ASYMMETRIC') {
    costParams.buyRate = modules.cost.params.buyRate;
    costParams.sellRate = modules.cost.params.sellRate;
  }
  const endParams = { mode: modules.end.id, cost: costParams };
  if (modules.end.params.feeRate !== undefined) endParams.feeRate = modules.end.params.feeRate;
  add('end_adjusted', ctrl('END_REGIME', [sym('portfolio')], endParams));
  add('transitions', ctrl('STATE_TRANSITION', [ctrl('FIELD', [sym('portfolio'), cst('position')])], {}));
  add('trade_groups', ctrl('TRADE_GROUP', [ctrl('FIELD', [sym('portfolio'), cst('position')])], {}));
  add('trading_output', ctrl('ASSEMBLE_TRADING', [
    sym('end_adjusted'), sym('transitions'), sym('trade_groups'), sym('execution'), sym('target_regime'),
  ], {}));

  const tradingAst = ctrl('PIPELINE', steps, { stepNames, label: 'trading-subtree' });
  const positionRegimeAst = buildPositionRegimeAst(sym('rawPosition'), modules.position);
  return { tradingAst, positionRegimeAst };
}

function buildFixedWeightBenchmarkAst(weights) {
  const K = weights.length;
  if (!K) err('E_BAD_CONFIG', 'FIXED_WEIGHT requires non-empty weights');
  const terms = [];
  for (let k = 0; k < K; k++) {
    const col = ctrl('MATRIX_COLUMN', [sym('assetReturns'), cst(k)], { assets: K });
    terms.push(op('*', cst(weights[k]), col));
  }
  let ast = terms[0];
  for (let k = 1; k < terms.length; k++) ast = op('+', ast, terms[k]);
  return ast;
}

function buildInitialPortfolioScanAst(initialWeights) {
  const K = initialWeights.length;
  if (!K) err('E_BAD_CONFIG', 'INITIAL_PORTFOLIO requires non-empty initialWeights');
  const inputs = [];
  const inputNames = [];
  for (let k = 0; k < K; k++) {
    inputs.push(ctrl('MATRIX_COLUMN', [sym('assetReturns'), cst(k)], { assets: K }));
    inputNames.push(`r${k}`);
  }
  const initState = { denom: 1, gross: 0 };
  const stateNames = ['denom', 'gross'];
  for (let k = 0; k < K; k++) { initState[`w${k}`] = initialWeights[k]; stateNames.push(`w${k}`); }
  const sumExpr = (terms) => terms.reduce((acc, term) => acc === null ? term : op('+', acc, term), null);
  const denom = sumExpr(Array.from({ length: K }, (_, k) => op('*', sym(`prev_w${k}`), op('+', cst(1), sym(`x_r${k}`)))));
  const gross = sumExpr(Array.from({ length: K }, (_, k) => op('*', sym(`prev_w${k}`), sym(`x_r${k}`))));
  const nanExpr = op('/', cst(0), cst(0));
  const update = { denom, gross };
  for (let k = 0; k < K; k++) {
    const next = op('/', op('*', sym(`prev_w${k}`), op('+', cst(1), sym(`x_r${k}`))), sym('cur_denom'));
    update[`w${k}`] = op('if', op('>', sym('cur_denom'), cst(0)), next, nanExpr);
  }
  const updateOrder = ['denom', 'gross', ...Array.from({ length: K }, (_, k) => `w${k}`)];
  const scan = ctrl('SCAN', inputs, {
    inputNames,
    lengthInput: 0,
    initState,
    stateNames,
    update,
    updateOrder,
    outputs: ['gross'],
    includeInitial: false,
    abortRule: 'denom <= 0 sets updated weights to NaN (invalid); gross propagates missing',
    stopOnNonFinite: false,
  });
  return ctrl('FIELD', [scan, cst('gross')]);
}

function buildBenchmarkAst(n) {
  const b = n.benchmark;
  if (!b) return null;
  const def = BENCHMARKS[b.type];
  if (b.type === 'BUY_AND_HOLD') {
    return bindAstSlots(def.executableTemplate, { price: sym('price') }, 'benchmark:BUY_AND_HOLD');
  }
  if (b.type === 'EXTERNAL_INDEX') {
    return bindAstSlots(def.executableTemplate, { benchmarkIndex: sym('benchmarkIndex') }, 'benchmark:EXTERNAL_INDEX');
  }
  if (b.type === 'CASH') {
    if (Array.isArray(b.cashReturns)) return cst(b.cashReturns);
    return bindAstSlots(def.executableTemplate, { annualRate: cst(b.annualRate), A: cst(n.evaluation.A) }, 'benchmark:CASH');
  }
  if (b.type === 'FIXED_WEIGHT') return buildFixedWeightBenchmarkAst(b.weights);
  if (b.type === 'INITIAL_PORTFOLIO') return buildInitialPortfolioScanAst(b.initialWeights);
  err('E_BAD_CONFIG', `unknown benchmark type ${b.type}`);
}

function canonicalStringify(v) {
  if (v === null || typeof v !== 'object') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(canonicalStringify).join(',') + ']';
  const keys = Object.keys(v).sort();
  return '{' + keys.map(k => JSON.stringify(k) + ':' + canonicalStringify(v[k])).join(',') + '}';
}
function hashCanonical(v) {
  return createHash('sha256').update(canonicalStringify(v)).digest('hex');
}

function analyzeAstTimeDependencies(ast) {
  const symbols = new Set();
  const operators = {};
  const calls = {};
  const controls = {};
  const reasons = [];
  let causal = true;
  function walk(node, context = 'ast') {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) { for (const x of node) walk(x, context); return; }
    if (node.type === 'symbol') {
      symbols.add(context === 'scan_update' ? `scan:${node.name}` : node.name);
      if (context === 'scan_update' && !/^(prev_|cur_|x_)/.test(node.name) && node.name !== 't_index' && node.name !== 'N') {
        causal = false;
        reasons.push(`SCAN update references non-state symbol "${node.name}"`);
      }
    }
    if (node.type === 'operator') operators[node.op] = (operators[node.op] || 0) + 1;
    if (node.type === 'call') calls[node.name] = (calls[node.name] || 0) + 1;
    if (node.type === 'control') {
      const op = String(node.op);
      controls[op] = (controls[op] || 0) + 1;
      if (op.toLowerCase() === 'scan') {
        const update = node.params?.update || {};
        for (const expr of Object.values(update)) walk(expr, 'scan_update');
        const order = node.params?.updateOrder;
        if (Array.isArray(order)) {
          for (const k of Object.keys(update)) if (!order.includes(k)) { causal = false; reasons.push(`SCAN state ${k} missing from updateOrder`); }
        }
      }
      if (Array.isArray(node.args)) for (const a of node.args) walk(a, context);
      if (node.params) for (const [k, v] of Object.entries(node.params)) {
        if (['update', 'initState', 'inputNames', 'stateNames', 'outputs', 'updateOrder'].includes(k)) continue;
        if (v && typeof v === 'object') walk(v, context);
      }
      return;
    }
    if (Array.isArray(node.args)) for (const a of node.args) walk(a, context);
    if (node.params) for (const v of Object.values(node.params)) if (v && typeof v === 'object') walk(v, context);
  }
  walk(ast);
  return {
    astHash: hashCanonical(ast),
    symbols: [...symbols].sort(),
    operators, calls, controls,
    causal,
    maxLookaheadRows: 0,
    reasons,
    derivedFromAst: true,
    basis: 'AST input/control/recurrence dependency scan (symbols, controls, SCAN update state prefixes)',
  };
}

export function compileBacktestConfig(rawConfig, options = {}) {
  const rawData = options.data ?? rawConfig?.data ?? null;
  const n = normalizeAndValidateConfig(rawConfig, rawData);
  const config = n.config;
  const data = n.data;
  const { modules, benchmark, evaluation, metricIds } = n;

  // 1-4: build selected subtrees from the definition library and bind parameters
  const { tradingAst, positionRegimeAst } = buildTradingAst(config, data, n, modules);
  const benchmarkAst = buildBenchmarkAst(n) ?? (data?.benchmarkReturns !== undefined ? sym('benchmarkReturns') : null);
  if (!benchmarkAst) err('E_BAD_CONFIG', 'benchmark definition is required (or provide benchmarkReturns)');

  const metricAsts = {};
  for (const id of metricIds) {
    const metric = METRIC_BY_ID.get(id);
    const bound = bindMetricAst(metric, config, evaluation, data);
    metricAsts[id] = { ...bound, ast: bound.ast };
  }
  const strategyNavAst = navScanNode(sym('strategyReturns'));
  const benchmarkNavAst = navScanNode(sym('benchmarkReturns'));

  // 5: recursive expansion + validation (no template slot may remain)
  const expansionStats = { constants: 0, symbols: 0, refs: 0, operators: {}, calls: {}, controls: {} };
  const collectStats = () => ({ constants: 0, symbols: 0, refs: 0, operators: {}, calls: {}, controls: {} });
  const expandTree = (ast) => {
    const stats = collectStats();
    expandAndValidateAst(ast, stats, 'root');
    for (const k of Object.keys(expansionStats)) {
      if (k === 'constants' || k === 'symbols' || k === 'refs') expansionStats[k] += stats[k] || 0;
      else for (const [kk, vv] of Object.entries(stats[k] || {})) expansionStats[k][kk] = (expansionStats[k][kk] || 0) + vv;
    }
    return stats;
  };
  const treesToExpand = { trading: tradingAst, positionRegime: positionRegimeAst, benchmark: benchmarkAst,
    strategyNav: strategyNavAst, benchmarkNav: benchmarkNavAst };
  for (const ast of Object.values(treesToExpand)) expandTree(ast);
  for (const id of metricIds) expandTree(metricAsts[id].ast);

  // 6: structural expansion evidence + no hidden business controls in production AST
  const forbiddenHiddenControls = ['series_sample_std', 'win_ratio', 'compound_nav', 'compound_final', 'fixed_weight_returns', 'initial_portfolio_returns', 'simulate_trading'];
  const hiddenUsed = forbiddenHiddenControls.filter(name => Object.hasOwn(expansionStats.controls, name) || Object.hasOwn(expansionStats.controls, name.toUpperCase()));

  // 7: kernel lowering / validation pass (scope is explicit: not a claim of full DSL stable-rewrite reuse)
  const rewriteEvidence = {
    stage: 'subject-kernel-lowering-and-validation',
    engine: 'quant-oplib subject J branch OPS kernels (resolveOperator) + exact infix semantics',
    scope: 'Maps ^ operator to registered pow kernel and validates every call/control kernel against the subject operator registry; general DSL stable rewrites remain in oplib/src/stable-rewrites.mjs on the subject formula path and are not claimed here.',
    powOperatorsLowered: 0,
    kernelCalls: [],
  };
  const tradingRewritten = stableRewritePass(tradingAst, rewriteEvidence);
  const positionRewritten = stableRewritePass(positionRegimeAst, rewriteEvidence);
  const benchmarkRewritten = stableRewritePass(benchmarkAst, rewriteEvidence);
  const strategyNavRewritten = stableRewritePass(strategyNavAst, rewriteEvidence);
  const benchmarkNavRewritten = stableRewritePass(benchmarkNavAst, rewriteEvidence);
  const metricRewritten = {};
  for (const id of metricIds) metricRewritten[id] = stableRewritePass(metricAsts[id].ast, rewriteEvidence);

  // 8: safe CSE pass (optional disable for numerical equivalence tests)
  const disabledCSE = options.disableCSE === true || config.disableCSE === true;
  const cseState = { shared: {}, map: new Map(), nextId: 1 };
  const cseTree = (ast) => disabledCSE ? ast : csePass(ast, cseState).ast;
  const shared = disabledCSE ? {} : cseState.shared;
  const finalTradingAst = cseTree(tradingRewritten);
  const finalPositionAst = cseTree(positionRewritten);
  const finalBenchmarkAst = cseTree(benchmarkRewritten);
  const finalStrategyNavAst = cseTree(strategyNavRewritten);
  const finalBenchmarkNavAst = cseTree(benchmarkNavRewritten);
  const finalMetricAsts = {};
  for (const id of metricIds) finalMetricAsts[id] = cseTree(metricRewritten[id]);

  (function countRefs(node) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) { for (const x of node) countRefs(x); return; }
    if (node.type === 'ref') expansionStats.refs++;
    if (Array.isArray(node.args)) for (const a of node.args) countRefs(a);
    if (node.params) for (const v of Object.values(node.params)) if (v && typeof v === 'object') countRefs(v);
  })({ type: 'root', args: [finalTradingAst, finalPositionAst, finalBenchmarkAst, finalStrategyNavAst, finalBenchmarkNavAst, ...Object.values(finalMetricAsts)], params: {} });

  const compiledAst = {
    schemaVersion: AST_SCHEMA_VERSION,
    module: 'quant-oplib-backtest-ast',
    version: DEFINITION_LIBRARY_VERSION,
    trading: finalTradingAst,
    positionRegime: finalPositionAst,
    benchmark: finalBenchmarkAst,
    navRecurrences: { strategy: finalStrategyNavAst, benchmark: finalBenchmarkNavAst },
    metrics: finalMetricAsts,
    shared,
    nodeTypes: { base: ['call', 'operator', 'const', 'symbol'], structuredControl: CONTROL_NODE_NAMES },
  };
  const astHash = hashCanonical(compiledAst);

  // 9: time dependency metadata derived from the actual compiled AST
  const tradingDeps = analyzeAstTimeDependencies(finalTradingAst);
  const benchmarkDeps = analyzeAstTimeDependencies(finalBenchmarkAst);
  const metricDeps = {};
  for (const id of metricIds) {
    metricDeps[id] = { timeDependency: METRIC_BY_ID.get(id).timeDependency, ...analyzeAstTimeDependencies(finalMetricAsts[id]) };
  }
  const timeDependencies = {
    schemaVersion: AST_SCHEMA_VERSION,
    derivedFromAst: true,
    trading: tradingDeps,
    benchmark: benchmarkDeps,
    metrics: metricDeps,
    causalAll: tradingDeps.causal && benchmarkDeps.causal && metricIds.every(id => metricDeps[id].causal),
    note: 'Static dependency analysis is derived from the compiled AST symbols/controls/SCAN state expressions; runtime availability check and future-perturbation tests enforce causality.',
  };

  const requiredConfirmationIds = collectRequiredConfirmationIds(n);
  const confirmedBusinessRules = evaluation.confirmedBusinessRules || [];
  const unresolvedConfirmations = requiredConfirmationIds.filter(id => !confirmedBusinessRules.includes(id));
  // Compute required confirmation IDs in normalized n for serialization.
  n.requiredConfirmationIds = requiredConfirmationIds;
  return {
    schemaVersion: BACKTEST_SCHEMA_VERSION,
    definitionLibraryVersion: DEFINITION_LIBRARY_VERSION,
    astSchemaVersion: AST_SCHEMA_VERSION,
    configId: config.id ?? null,
    config,
    normalized: { ...n, data: undefined },
    metricIds,
    tradingAst: finalTradingAst,
    positionRegimeAst: finalPositionAst,
    benchmarkAst: finalBenchmarkAst,
    strategyNavAst: finalStrategyNavAst,
    benchmarkNavAst: finalBenchmarkNavAst,
    metricAsts: finalMetricAsts,
    metricVariants: Object.fromEntries(metricIds.map(id => [id, metricAsts[id].variantId ?? metricAsts[id].id])),
    shared,
    compiledAst,
    astHash,
    configHash: hashCanonical(config),
    definitionsHash: hashCanonical(dumpDefinitions()),
    expansionEvidence: {
      status: 'expanded',
      baseNodes: { constants: expansionStats.constants, symbols: expansionStats.symbols, refs: expansionStats.refs, operators: expansionStats.operators, calls: expansionStats.calls },
      structuredControlNodes: expansionStats.controls,
      templatesUsed: Object.fromEntries(metricIds.map(id => [id, METRIC_BY_ID.get(id).templateId])),
      templateVariantsUsed: Object.fromEntries(metricIds.map(id => [id, metricAsts[id].variantId ?? metricAsts[id].id])),
      reusedTemplates: Object.fromEntries(metricIds.map(id => [id, METRIC_BY_ID.get(id).reuseTemplate])),
      hiddenBusinessControlsUsed: hiddenUsed,
      cseDisabled: disabledCSE,
    },
    timeDependencies,
    rewriteEvidence,
    cse: { sharedCount: Object.keys(shared).length, sharedIds: Object.keys(shared), disabled: disabledCSE,
      note: 'sharedCount is static AST sharing count; actual runtime reuse is reported separately as execution.cseCache.hits' },
    ambiguities: AMBIGUITIES.map(a => a.id),
    requiredConfirmationIds,
    unresolvedConfirmations,
    fieldMapping: n.fieldMapping,
    schemaVersionUsed: BACKTEST_SCHEMA_VERSION,
  };
}

// ---------- data preparation / execution ----------
function normalizeNumericArray(v, name) {
  if (!Array.isArray(v)) err('E_BAD_DATA', `${name} must be an array`);
  const out = new Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const x = v[i];
    if (x === null || x === undefined) { out[i] = NaN; continue; }
    if (typeof x !== 'number') { out[i] = NaN; continue; }
    if (!Number.isFinite(x) && !Number.isNaN(x)) err('E_NONFINITE_INPUT', `${name} contains non-finite value ${x}`);
    out[i] = x;
  }
  return out;
}

const SOURCE_CANONICAL = {
  closePriceSource: 'closePrices', closePrices: 'closePrices', price: 'closePrices',
  signal: 'signal', standardSignal: 'signal',
  openPrices: 'openPrices', assetReturns: 'assetReturns', cashReturns: 'cashReturns',
  benchmarkIndex: 'benchmarkIndex', indexLevel: 'benchmarkIndex',
  strategyReturns: 'strategyReturns', benchmarkReturns: 'benchmarkReturns',
  position: 'position', turnover: 'turnover', riskFreeReturns: 'riskFreeReturns',
  riskFreeRate: 'riskFreeReturns', riskFreeSeries: 'riskFreeReturns', tradeReturns: 'tradeReturns',
};
const SOURCE_AVAILABILITY_ALIASES = {
  signal: ['signal', 'standardizedSignal', 'standardized_signal', 'tradingSignal', 'trading_signal'],
  closePrices: ['closePrices', 'close_prices', 'close', 'price'],
  openPrices: ['openPrices', 'open_prices', 'open'],
  assetReturns: ['assetReturns', 'asset_returns'],
  cashReturns: ['cashReturns', 'cash_returns'],
  benchmarkIndex: ['benchmarkIndex', 'benchmark_index', 'indexLevel', 'index_level'],
  strategyReturns: ['strategyReturns', 'strategy_returns', 'returns'],
  benchmarkReturns: ['benchmarkReturns', 'benchmark_returns'],
  position: ['position', 'positions'],
  turnover: ['turnover', 'turnovers'],
  riskFreeReturns: ['riskFreeReturns', 'riskFreeRate', 'riskFreeSeries'],
  tradeReturns: ['tradeReturns', 'trade_returns', 'tradePnL'],
};

function prepareSymbols(config, data, evalCfg) {
  const symbols = {};
  if (data && typeof data === 'object') {
    for (const [k, v] of Object.entries(data)) {
      if (v === undefined) continue;
      if (k === 'availableAt' || k === 'decisionTimes' || k === 'validMask' || k === 'dates' || k === 'benchmarkDates' || k === 'assetDates') {
        symbols[k] = v;
      } else if (Array.isArray(v) && v.length && Array.isArray(v[0])) {
        symbols[k] = v.map(row => Array.isArray(row) ? row.map(x => (typeof x === 'number' ? x : NaN)) : NaN);
      } else if (typeof v === 'number') {
        symbols[k] = v;
      } else if (Array.isArray(v)) {
        symbols[k] = normalizeNumericArray(v, k);
      } else {
        symbols[k] = v;
      }
    }
  }
  // Fixed unified intermediate aliases.
  if (symbols.strategyReturns === undefined && symbols.returns !== undefined) symbols.strategyReturns = symbols.returns;
  if (symbols.signal === undefined && symbols.standardizedSignal !== undefined) symbols.signal = symbols.standardizedSignal;
  if (symbols.price === undefined) {
    if (Array.isArray(symbols.closePrices)) symbols.price = symbols.closePrices;
  }
  if (symbols.closePrices === undefined && Array.isArray(symbols.price)) symbols.closePrices = symbols.price;
  if (symbols.closePriceSource === undefined) {
    if (Array.isArray(symbols.closePrices)) symbols.closePriceSource = symbols.closePrices;
    else if (Array.isArray(symbols.price)) symbols.closePriceSource = symbols.price;
    else symbols.closePriceSource = null;
  }
  if (symbols.benchmarkIndex === undefined && symbols.indexLevel !== undefined) symbols.benchmarkIndex = symbols.indexLevel;
  if (symbols.availableAt === undefined && symbols.available_at !== undefined) symbols.availableAt = symbols.available_at;
  if (symbols.decisionTimes === undefined && symbols.decision_at !== undefined) symbols.decisionTimes = symbols.decision_at;
  // riskFreeReturns unified intermediate: explicit data series has priority, else config evaluation.
  if (symbols.riskFreeReturns !== undefined && symbols.riskFreeReturns !== null) {
    symbols.riskFreeReturns = Array.isArray(symbols.riskFreeReturns) ? normalizeNumericArray(symbols.riskFreeReturns, 'riskFreeReturns') : symbols.riskFreeReturns;
  } else if (evalCfg.rfSeries) symbols.riskFreeReturns = evalCfg.rfSeries.slice();
  else symbols.riskFreeReturns = evalCfg.rfRate;
  symbols.riskFreeRate = symbols.riskFreeReturns;
  symbols.riskFreeSeries = symbols.riskFreeReturns;
  // decisionTimes scalar (subject decision_at may be scalar) broadcasts over available row count
  if (symbols.decisionTimes !== undefined && symbols.decisionTimes !== null && !Array.isArray(symbols.decisionTimes)) {
    const ref = ['signal', 'closePrices', 'strategyReturns', 'position', 'price', 'openPrices']
      .map(k => symbols[k]).find(v => Array.isArray(v));
    symbols.decisionTimes = new Array(ref ? ref.length : 0).fill(symbols.decisionTimes);
  }
  for (const k of ['closePrices', 'closePriceSource', 'openPrices', 'assetReturns', 'dates', 'cashReturns', 'benchmarkIndex', 'validMask', 'tradeReturns', 'availableAt', 'decisionTimes', 'signalReturns', 'strategyNav', 'benchmarkNav', 'position', 'turnover', 'targetPosition', 'benchmarkDates', 'assetDates']) {
    if (symbols[k] === undefined) symbols[k] = null;
  }
  if (symbols.cashReturns === null) {
    const regimeRaw = config.regime;
    const cashRaw = regimeRaw?.cash;
    if (cashRaw && Array.isArray(cashRaw.cashReturns)) symbols.cashReturns = cashRaw.cashReturns;
  }
  // Capture raw source arrays before derived simulation outputs overwrite symbols.
  const sourceArrays = {};
  for (const key of ['signal', 'closePrices', 'openPrices', 'assetReturns', 'cashReturns', 'dates', 'benchmarkIndex', 'position', 'turnover', 'tradeReturns', 'riskFreeReturns']) {
    const v = symbols[key];
    sourceArrays[key] = Array.isArray(v) ? v : (typeof v === 'number' && key === 'riskFreeReturns' ? v : null);
  }
  sourceArrays.strategyReturns = Array.isArray(symbols.strategyReturns) ? symbols.strategyReturns : null;
  sourceArrays.benchmarkReturns = Array.isArray(symbols.benchmarkReturns) ? symbols.benchmarkReturns : null;
  if (!sourceArrays.closePrices && Array.isArray(symbols.price)) sourceArrays.closePrices = symbols.price;
  return { symbols, sourceArrays };
}

function collectUsedSourceNames(compiled, sourceArrays) {
  const names = new Set();
  const visited = new Set();
  function walk(node) {
    if (!node || typeof node !== 'object') return;
    if (visited.has(node)) return;
    visited.add(node);
    if (Array.isArray(node)) { for (const x of node) walk(x); return; }
    if (node.type === 'symbol') { names.add(node.name); return; }
    if (Array.isArray(node.args)) for (const a of node.args) walk(a);
    if (node.params) for (const v of Object.values(node.params)) if (v && typeof v === 'object') walk(v);
    for (const [k, v] of Object.entries(node)) {
      if (k === 'args' || k === 'params') continue;
      if (v && typeof v === 'object') walk(v);
    }
  }
  walk(compiled.compiledAst);
  const used = new Set();
  for (const symName of names) {
    const canonical = SOURCE_CANONICAL[symName];
    if (!canonical) continue;
    if (sourceArrays[canonical] === undefined || sourceArrays[canonical] === null) continue;
    used.add(canonical);
  }
  return [...used].sort();
}

function findAvailabilityForSource(source, dataAvail) {
  if (Array.isArray(dataAvail)) return { kind: 'global', value: dataAvail };
  if (!dataAvail || typeof dataAvail !== 'object') return { kind: 'missing', value: null };
  const candidates = SOURCE_AVAILABILITY_ALIASES[source] || [source];
  for (const key of candidates) {
    if (Object.prototype.hasOwnProperty.call(dataAvail, key)) return { kind: 'source', value: dataAvail[key], key };
  }
  return { kind: 'missing', value: null };
}

function buildAvailabilityForUsedSources(usedSources, sourceArrays, data, symbols) {
  const decisionTimes = symbols.decisionTimes;
  const dataAvail = data?.availableAt ?? symbols.availableAt;
  if (!dataAvail || !Array.isArray(decisionTimes)) return { checked: false, availableAt: null, decisionTimes, preViolations: [], usedSources, mode: 'none' };
  const preViolations = [];
  // Global availability axis shared by all sources: check once per period, but
  // verify every actually used source has the same time length (fail closed).
  if (Array.isArray(dataAvail)) {
    if (dataAvail.length !== decisionTimes.length) {
      preViolations.push({ source: null, index: null, availableAt: null, decisionTime: null, reason: 'decision_times_length_mismatch', expected: dataAvail.length, got: decisionTimes.length });
      return { checked: true, availableAt: null, decisionTimes, preViolations, usedSources, mode: 'global-invalid' };
    }
    for (const source of usedSources) {
      const src = sourceArrays[source];
      if (Array.isArray(src) && src.length !== dataAvail.length) {
        preViolations.push({ source, index: null, availableAt: null, decisionTime: null, reason: 'availability_length_mismatch', expected: src.length, got: dataAvail.length });
      }
    }
    return { checked: true, availableAt: dataAvail, decisionTimes, preViolations, usedSources, mode: 'global' };
  }
  // Per-source availability map: check only actually used data sources.
  const map = {};
  for (const source of usedSources) {
    const src = sourceArrays[source];
    const srcLen = Array.isArray(src) ? src.length : null;
    const found = findAvailabilityForSource(source, dataAvail);
    if (found.kind === 'missing' || !Array.isArray(found.value)) { map[source] = null; continue; }
    const arr = found.value;
    if (srcLen !== null && arr.length !== srcLen) {
      map[source] = null;
      preViolations.push({ source, index: null, availableAt: null, decisionTime: null, reason: 'availability_length_mismatch', expected: srcLen, got: arr.length });
      continue;
    }
    if (arr.length !== decisionTimes.length) {
      map[source] = null;
      preViolations.push({ source, index: null, availableAt: null, decisionTime: null, reason: 'decision_times_length_mismatch', expected: arr.length, got: decisionTimes.length });
      continue;
    }
    map[source] = arr;
  }
  return { checked: true, availableAt: map, decisionTimes, preViolations, usedSources, mode: 'per-source' };
}

function availabilityControlLocal(availableAt, decisionTimes, validMask) {
  const ast = ctrl('availability', [cst(availableAt), cst(decisionTimes), validMask === undefined ? null : cst(validMask)]);
  return evaluateAst(ast, {}, {});
}

function runTimeDependencyCheck(compiled, availabilityInfo, evalCfg) {
  const check = { checked: false, passed: null, usedSymbols: availabilityInfo.usedSources, violations: [], source: null };
  if (!availabilityInfo.checked) {
    if (evalCfg.requireTimestamps) {
      check.checked = true; check.passed = false;
      check.violations = [{ index: null, reason: 'missing_availability_timestamps' }];
      check.source = 'missing data.availableAt or decisionTimes';
    }
    return check;
  }
  check.checked = true;
  check.source = availabilityInfo.mode === 'global' ? 'global availableAt vs decisionTimes (all used sources length-checked)' : 'per-used-data-source availableAt vs decisionTimes';
  let rep;
  if (!Array.isArray(availabilityInfo.availableAt) && !(availabilityInfo.availableAt && typeof availabilityInfo.availableAt === 'object')) {
    rep = { passed: false, violations: [], N: 0, validCount: 0, missingTimestampCount: 0, unparseableCount: 0, lateCount: 0, rows: [] };
  } else {
    try { rep = availabilityControlLocal(availabilityInfo.availableAt, availabilityInfo.decisionTimes, null); }
    catch (e) { rep = { passed: false, violations: [{ index: null, reason: e.message }], N: 0, validCount: 0 }; }
  }
  const violations = [...availabilityInfo.preViolations, ...rep.violations];
  check.availability = { ...rep, violations, passed: rep.passed && availabilityInfo.preViolations.length === 0 };
  check.violations = violations;
  check.passed = violations.length === 0 && rep.passed;
  return check;
}

function normalizeBenchmark(result, N) {
  if (typeof result === 'number') return new Array(N).fill(result);
  if (!Array.isArray(result)) err('E_BAD_OUTPUT', 'benchmark returns must be a number or array');
  if (result.length !== N) err('E_BAD_DATA', `benchmark returns length ${result.length} != strategy period count ${N}`);
  return result;
}

function normalizeMetricResult(val) {
  if (val === null || val === undefined) return null;
  if (typeof val === 'number') return Number.isFinite(val) ? val : null;
  if (Array.isArray(val)) return val.map(normalizeMetricResult);
  if (typeof val === 'object') {
    const o = { ...val };
    for (const [k, v] of Object.entries(o)) {
      if (typeof v === 'number' && !Number.isFinite(v)) o[k] = null;
      else if (Array.isArray(v)) o[k] = v.map(x => (typeof x === 'number' && !Number.isFinite(x) ? null : x));
      else if (v && typeof v === 'object') o[k] = normalizeMetricResult(v);
    }
    return o;
  }
  return val;
}

function finiteSeries(arr) {
  return Array.isArray(arr) && arr.length > 0 && arr.every(x => typeof x === 'number' && Number.isFinite(x));
}
function sampleStdSimple(arr) {
  if (!finiteSeries(arr) || arr.length < 2) return NaN;
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  return Math.sqrt(arr.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (arr.length - 1));
}
function classifyMetricBoundary(id, symbols, evalCfg, N, normalized) {
  const val = normalized && typeof normalized === 'object' && !Array.isArray(normalized) ? normalized.value : normalized;
  if (val !== null && val !== undefined) return { status: 'OK', reason: null };
  if (id === 'time_availability') {
    const details = normalized && typeof normalized === 'object' ? normalized : null;
    return { status: 'INVALID', reason: details?.violations?.[0]?.reason ?? 'availability_invalid_or_missing_timestamps' };
  }
  if (['signal_sharpe', 'sharpe_ratio', 'benchmark_sharpe'].includes(id)) {
    const returns = id === 'benchmark_sharpe' ? symbols.benchmarkReturns
      : (id === 'signal_sharpe' && Array.isArray(symbols.signalReturns) ? symbols.signalReturns : symbols.strategyReturns);
    const rf = symbols.riskFreeReturns;
    if (!Array.isArray(returns) || returns.length < 2) return { status: 'INVALID', reason: 'insufficient_periods' };
    if (rf !== null && rf !== undefined && !(typeof rf === 'number' && Number.isFinite(rf))) {
      if (!Array.isArray(rf) || rf.length !== returns.length || !finiteSeries(rf)) return { status: 'INVALID', reason: 'missing_or_non_finite_risk_free' };
    }
    const e = returns.map((r, i) => r - (Array.isArray(rf) ? rf[i] : (typeof rf === 'number' ? rf : 0)));
    if (!finiteSeries(e)) return { status: 'INVALID', reason: 'missing_or_non_finite_returns' };
    const sd = sampleStdSimple(e);
    if (!Number.isFinite(sd)) return { status: 'INVALID', reason: 'non_finite_std' };
    if (sd === 0) return { status: 'INVALID', reason: 'zero_std' };
    return { status: 'INVALID', reason: 'invalid_metric_result' };
  }
  if (id === 'win_rate') {
    if (evalCfg.winRateMode === 'TRADE_LEVEL') return { status: 'INVALID', reason: 'missing_or_non_finite_tradeReturns' };
    if (evalCfg.winRateMode === 'HOLDING_PERIOD') {
      const pos = symbols.position, ret = symbols.strategyReturns;
      if (!Array.isArray(pos) || !Array.isArray(ret)) return { status: 'INVALID', reason: 'missing_or_non_finite_input' };
      const held = pos.map((w, i) => ({ w, r: ret[i] })).filter(x => x.w !== 0);
      if (held.length === 0) return { status: 'INVALID', reason: 'no_held_periods' };
    }
    return { status: 'INVALID', reason: 'missing_or_non_finite_input' };
  }
  if (['annual_return', 'excess_return', 'max_drawdown'].includes(id)) {
    const nav = symbols.strategyNav;
    if (!Array.isArray(nav) || nav.length < 2) return { status: 'INVALID', reason: 'no_valid_periods' };
    if (!finiteSeries(nav)) return { status: 'INVALID', reason: 'missing_or_non_finite_nav' };
    if (nav.some(v => v <= 0)) return { status: 'INVALID', reason: 'nonpositive_nav' };
    return { status: 'INVALID', reason: 'invalid_metric_result' };
  }
  if (id === 'open_count') return { status: 'INVALID', reason: 'missing_or_non_finite_position' };
  if (['holding_ratio', 'avg_holding_all', 'avg_holding_hold', 'signal_mean_duration', 'nonzero_ratio'].includes(id)) {
    return { status: 'INVALID', reason: 'missing_input_or_no_segments' };
  }
  if (['annual_turnover', 'open_frequency'].includes(id)) return { status: 'INVALID', reason: 'no_valid_periods_or_missing_input' };
  return { status: 'INVALID', reason: 'invalid_metric_result' };
}

function validateRequiredData(compiled, data, symbols, sourceArrays, n) {
  const missingDataFields = [];
  const hasSignal = Array.isArray(symbols.signal);
  const hasClose = Array.isArray(symbols.closePrices);
  const hasReturns = Array.isArray(symbols.assetReturns);
  const hasStrategyReturns = Array.isArray(data.strategyReturns);
  const simulation = hasSignal && (hasClose || hasReturns);
  if (!simulation && !hasStrategyReturns) {
    missingDataFields.push('signal+closePrices/assetReturns or strategyReturns');
  }
  if (simulation) {
    const exec = n.modules.execution.id;
    if (exec === 'NEXT_OPEN') {
      if (!Array.isArray(symbols.openPrices)) missingDataFields.push('openPrices');
      if (!hasClose) missingDataFields.push('closePrices');
    }
    if (['WEEKLY', 'MONTHLY'].includes(n.modules.rebalance.id) && !Array.isArray(symbols.dates)) missingDataFields.push('dates');
    if (n.modules.cash.id === 'INTEREST_RETURN') {
      const cashP = n.modules.cash.params;
      if (!Array.isArray(symbols.cashReturns) && !(Array.isArray(cashP.cashReturns)) && !(typeof cashP.annualRate === 'number')) missingDataFields.push('cashReturns or annualRate');
    }
  }
  if (n.metricIds.includes('win_rate') && n.evaluation.winRateMode === 'TRADE_LEVEL' && !Array.isArray(symbols.tradeReturns)) {
    missingDataFields.push('tradeReturns');
  }
  if (n.benchmark) {
    const t = n.benchmark.type;
    if (t === 'BUY_AND_HOLD' && !Array.isArray(symbols.closePrices) && !Array.isArray(symbols.price)) missingDataFields.push('price/closePrices');
    if (t === 'EXTERNAL_INDEX' && !Array.isArray(symbols.benchmarkIndex)) missingDataFields.push('benchmarkIndex');
    if ((t === 'FIXED_WEIGHT' || t === 'INITIAL_PORTFOLIO') && !Array.isArray(symbols.assetReturns)) missingDataFields.push('assetReturns');
  } else if (!Array.isArray(symbols.benchmarkReturns)) missingDataFields.push('benchmarkReturns');
  if (missingDataFields.length) {
    err('E_MISSING_DATA', `missing required data fields: ${[...new Set(missingDataFields)].join(', ')}`, { missingDataFields: [...new Set(missingDataFields)] });
  }
  return { simulation, mode: simulation ? 'simulated' : 'precomputed' };
}

export function executeBacktest(compiledInput, dataInput, options = {}) {
  const compiled = typeof compiledInput === 'string' ? deserializeBacktestPlan(compiledInput) : compiledInput;
  if (!compiled || !compiled.compiledAst) err('E_BAD_CONFIG', 'executeBacktest requires object returned by compileBacktestConfig or deserializeBacktestPlan');
  const config = compiled.config;
  const rawData = dataInput ?? options.data ?? config.data;
  if (!rawData || typeof rawData !== 'object') err('E_BAD_DATA', 'backtest data object is required');
  const dataAlias = normalizeDataFieldAliases(rawData);
  const data = dataAlias.data;
  const dataFieldMapping = dataAlias.mapping;
  const evalCfg = compiled.normalized.evaluation;
  const n = compiled.normalized;
  const { symbols, sourceArrays } = prepareSymbols(config, data, evalCfg);
  const shape = validateRequiredData(compiled, data, symbols, sourceArrays, n);

  const sharedCache = {};
  const evalStats = { cacheHits: 0, cacheMisses: 0, astEvaluations: 0, scans: 0 };
  const evalCached = (ast, syms, T = null, Ncols = null) => {
    evalStats.astEvaluations++;
    return evaluateAst(ast, syms, { shared: compiled.shared, cache: sharedCache, stats: evalStats, T, N: Ncols, dates: syms.dates || null });
  };

  // Actual input dependency sources and point-in-time availability check.
  const usedSources = collectUsedSourceNames(compiled, sourceArrays);
  const availabilityInfo = buildAvailabilityForUsedSources(usedSources, sourceArrays, data, symbols);
  if (availabilityInfo.availableAt) {
    symbols.availableAtForMetric = availabilityInfo.availableAt;
    symbols.availableAt = availabilityInfo.availableAt;
  } else if (availabilityInfo.checked) {
    symbols.availableAt = availabilityInfo.availableAt;
  }
  if (availabilityInfo.decisionTimes && Array.isArray(availabilityInfo.decisionTimes)) symbols.decisionTimes = availabilityInfo.decisionTimes;

  let tradingOutput = null;
  if (shape.simulation) {
    const tradingResult = evalCached(compiled.tradingAst, symbols, null, null);
    if (!tradingResult || !Array.isArray(tradingResult.returns)) err('E_OPERATOR_RUNTIME', 'trading simulation failed to produce returns');
    tradingOutput = tradingResult;
    symbols.position = tradingResult.position;
    symbols.targetPosition = tradingResult.targetPosition ?? null;
    symbols.strategyReturns = tradingResult.returns;
    symbols.strategyNav = tradingResult.nav;
    symbols.strategyFinalNav = tradingResult.finalNav;
    if (symbols.turnover === null || symbols.turnover === undefined) symbols.turnover = tradingResult.turnover;
    if (Array.isArray(symbols.signal) && symbols.signal.length === tradingResult.N + 1) symbols.signal = symbols.signal.slice(0, tradingResult.N);
  } else {
    symbols.strategyReturns = Array.isArray(symbols.strategyReturns) ? symbols.strategyReturns : normalizeNumericArray(data.strategyReturns, 'strategyReturns');
    if (Array.isArray(data.position)) {
      symbols.rawPosition = data.position;
      symbols.position = evalCached(compiled.positionRegimeAst, symbols, data.position.length, 1);
    } else symbols.position = new Array(symbols.strategyReturns.length).fill(NaN);
    if (symbols.turnover === null || symbols.turnover === undefined) {
      const p = symbols.position;
      symbols.turnover = new Array(p.length);
      let prev = 0;
      for (let i = 0; i < p.length; i++) {
        symbols.turnover[i] = (typeof p[i] === 'number' && Number.isFinite(p[i]) && typeof prev === 'number' && Number.isFinite(prev)) ? Math.abs(p[i] - prev) : NaN;
        prev = p[i];
      }
    }
    symbols.strategyNav = evalCached(compiled.strategyNavAst, symbols, symbols.strategyReturns.length + 1, 1);
  }

  const strategyReturns = symbols.strategyReturns;
  if (!Array.isArray(strategyReturns) || !strategyReturns.length) err('E_NO_PERIODS', 'no valid backtest return periods (N=0)', { N: 0 });
  const strategyReturnsFinite = finiteSeries(strategyReturns);
  const N = strategyReturns.length;
  if (!Array.isArray(symbols.strategyNav) || symbols.strategyNav.length !== N + 1) {
    symbols.strategyNav = evalCached(compiled.strategyNavAst, symbols, N + 1, 1);
  }
  if (!Array.isArray(symbols.strategyNav) || symbols.strategyNav.length !== N + 1) err('E_OPERATOR_RUNTIME', `strategyNav length ${symbols.strategyNav?.length} != N+1 (${N + 1})`);
  // Length alignment for period series
  for (const key of ['position', 'turnover', 'signal']) {
    if (Array.isArray(symbols[key]) && symbols[key].length !== N) {
      err('E_BAD_DATA', `${key} length ${symbols[key].length} does not align with return periods N=${N}`);
    }
  }
  if (Array.isArray(symbols.riskFreeReturns) && symbols.riskFreeReturns.length !== N) {
    const hasSharpe = compiled.metricIds.some(id => METRIC_BY_ID.get(id).templateId === 'SHARPE');
    if (hasSharpe) err('E_BAD_DATA', `riskFreeReturns length ${symbols.riskFreeReturns.length} != return periods N=${N}`);
  }

  // Benchmark returns and benchmark NAV computed once by shared AST recurrence.
  let benchmarkReturns;
  if (compiled.benchmarkAst && config.benchmark !== undefined) {
    if (data.benchmarkDates && data.dates) {
      const a = JSON.stringify(data.benchmarkDates), b = JSON.stringify(data.dates);
      if (a !== b) err('E_BAD_DATA', 'benchmarkDates differs from strategy evaluation dates');
    }
    const raw = evalCached(compiled.benchmarkAst, symbols, N, 1);
    benchmarkReturns = normalizeBenchmark(raw, N);
  } else if (Array.isArray(symbols.benchmarkReturns)) {
    benchmarkReturns = symbols.benchmarkReturns;
    if (benchmarkReturns.length !== N) err('E_BAD_DATA', `benchmarkReturns length ${benchmarkReturns.length} != strategy period count ${N}`);
  } else if (symbols.benchmarkReturns !== null && symbols.benchmarkReturns !== undefined) {
    benchmarkReturns = normalizeBenchmark(symbols.benchmarkReturns, N);
  } else err('E_BAD_CONFIG', 'benchmark is required');
  symbols.benchmarkReturns = benchmarkReturns;
  symbols.benchmarkNav = evalCached(compiled.benchmarkNavAst, symbols, N + 1, 1);
  if (!Array.isArray(symbols.benchmarkNav) || symbols.benchmarkNav.length !== N + 1) err('E_OPERATOR_RUNTIME', 'benchmarkNav length mismatch');

  // Time dependency / point-in-time check uses actual source dependencies.
  const timeCheck = runTimeDependencyCheck(compiled, availabilityInfo, evalCfg);
  if (timeCheck.checked && timeCheck.passed === false && (evalCfg.strictAvailability || options.throwOnLookahead)) {
    err('E_LOOKAHEAD', 'point-in-time availability check failed: future or missing timestamps detected', { violations: timeCheck.violations.slice(0, 50), count: timeCheck.violations.length });
  }

  // Evaluate metrics exclusively from compiled ASTs using shared execution cache.
  const metrics = {};
  const metricsList = [];
  const exceptions = [];
  for (const id of compiled.metricIds) {
    const def = METRIC_BY_ID.get(id);
    const ast = compiled.metricAsts[id];
    let raw;
    if (id === 'time_availability' && (!availabilityInfo.checked || availabilityInfo.mode === 'global-invalid')) {
      raw = {
        value: NaN, N: 0, validCount: 0, missingTimestampCount: 0, unparseableCount: 0, lateCount: 0, lateTimestampCount: 0,
        violations: availabilityInfo.checked && availabilityInfo.preViolations.length
          ? availabilityInfo.preViolations
          : [{ source: null, index: null, availableAt: null, decisionTime: null, reason: 'missing_availableAt_or_decisionTimes' }],
        passed: false, rows: [],
      };
    } else if (id === 'time_availability' && symbols.availableAt !== null && typeof symbols.availableAt === 'object' && !Array.isArray(symbols.availableAt)) {
      // ensure validMask handled as global; pass to availability control through slot binding symbol validMask
      raw = evalCached(ast, symbols, N, 1);
    } else {
      try { raw = evalCached(ast, symbols, N, 1); }
      catch (e) { if (e instanceof OplibError) throw e; err('E_OPERATOR_RUNTIME', `metric ${id} evaluation failed: ${e.message}`); }
    }
    const normalized = normalizeMetricResult(raw);
    const isObjectResult = raw && typeof raw === 'object' && !Array.isArray(raw);
    const value = isObjectResult ? normalized.value : normalized;
    const entry = {
      id, order: def.order, name: def.name, templateId: def.templateId,
      templateVariant: compiled.metricVariants?.[id] ?? compiled.expansionEvidence?.templateVariantsUsed?.[id] ?? def.templateId,
      reuseTemplate: def.reuseTemplate, mathDefinition: def.mathDefinition, value,
    };
    if (isObjectResult) {
      entry.details = normalized;
      entry.passed = normalized.passed ?? null;
    }
    const boundary = classifyMetricBoundary(id, symbols, evalCfg, N, normalized);
    entry.status = boundary.status;
    entry.reason = boundary.reason;
    if (boundary.status !== 'OK') exceptions.push({ metric: id, status: boundary.status, reason: boundary.reason });
    metrics[id] = entry;
    metricsList.push(entry);
  }

  const availabilityReport = metrics.time_availability?.details ?? (timeCheck.availability || null);
  const certificationReasons = [];
  if (timeCheck.checked && timeCheck.passed === false) certificationReasons.push('E_LOOKAHEAD_OR_MISSING_TIMESTAMP');
  if (metrics.time_availability && metrics.time_availability.passed === false) certificationReasons.push('TIME_AVAILABILITY_FAILED');
  if (!timeCheck.checked && evalCfg.requireTimestamps) certificationReasons.push('MISSING_AVAILABILITY_TIMESTAMPS');
  const certified = certificationReasons.length === 0;

  const requiredConfirmationIds = compiled.requiredConfirmationIds || collectRequiredConfirmationIds(n);
  const confirmedBusinessRules = evalCfg.confirmedBusinessRules || [];
  const unresolvedConfirmations = requiredConfirmationIds.filter(id => !confirmedBusinessRules.includes(id));
  if (evalCfg.requireConfirmed && unresolvedConfirmations.length) {
    err('E_UNCONFIRMED_BUSINESS_RULE', `unconfirmed business rules: ${unresolvedConfirmations.join(', ')}`, { unresolvedConfirmations });
  }
  const productionBlockers = [];
  if (!certified) productionBlockers.push('time_availability_not_passed');
  if (unresolvedConfirmations.length) productionBlockers.push('unconfirmed_business_rules');
  if (!timeCheck.checked) productionBlockers.push('availability_timestamps_not_checked');
  if (compiled.expansionEvidence?.hiddenBusinessControlsUsed?.length) productionBlockers.push('hidden_business_controls_in_ast');
  const productionReady = productionBlockers.length === 0;

  // Normalize data for input hash (raw alias-normalized input with plain JSON types)
  const inputDataHash = hashCanonical(data);
  const runRecord = {
    schemaVersion: BACKTEST_SCHEMA_VERSION,
    configVersion: config.version ?? 'unversioned',
    definitionLibraryVersion: compiled.definitionLibraryVersion,
    astSchemaVersion: compiled.astSchemaVersion,
    operatorLibraryVersion: 'quant-oplib-step4/J-1.0.0',
    mathjsVersion: '15.3.0',
    runtime: { node: process.version, platform: process.platform, arch: process.arch },
    normalizedConfig: compiled.config,
    configHash: compiled.configHash,
    definitionsHash: compiled.definitionsHash,
    inputDataHash,
    inputDataFields: Object.keys(data).sort(),
    compiledAstHash: compiled.astHash,
    astHash: compiled.astHash,
    executionPath: 'compileBacktestConfig -> executeBacktest -> evaluateAst (subject OPS kernels + structured controls)',
    timeAlignment: {
      asofSources: usedSources,
      availableAtProvided: availabilityInfo.checked,
      decisionTimesProvided: Array.isArray(symbols.decisionTimes),
      executionRegime: n.modules.execution.id,
      rebalanceRegime: n.modules.rebalance.id,
      priceRows: Array.isArray(sourceArrays.closePrices) ? sourceArrays.closePrices.length : (Array.isArray(sourceArrays.signal) ? sourceArrays.signal.length : null),
      returnPeriods: N,
      fieldMapping: compiled.fieldMapping,
      dataFieldMapping,
    },
    cseCache: {
      sharedNodes: Object.keys(compiled.shared || {}).length,
      hits: evalStats.cacheHits,
      misses: evalStats.cacheMisses,
      astEvaluations: evalStats.astEvaluations,
      note: 'hits/misses are actual runtime ref-cache lookups; sharedNodes is static AST sharing count and is not equated with saved work',
    },
    metrics: metricsList.map(m => ({ id: m.id, value: m.value, status: m.status, reason: m.reason })),
    exceptions,
    productionReady,
    productionBlockers,
    confirmationRequired: requiredConfirmationIds,
    unresolvedConfirmations,
  };

  const cert = {
    passed: certified,
    reasons: certificationReasons,
    productionReady,
    productionBlockers,
    confirmationRequired: requiredConfirmationIds,
    unresolvedConfirmations,
    policy: 'point-in-time availability enforced when timestamps are supplied; lookahead data cannot pass certification; strictAvailability=true throws E_LOOKAHEAD; unconfirmed business rules are never marked productionReady',
  };

  return {
    ok: true,
    module: 'quant-oplib-backtest',
    version: DEFINITION_LIBRARY_VERSION,
    configId: compiled.configId,
    mode: shape.mode,
    N,
    A: evalCfg.A,
    metrics,
    metricsList,
    strategy: {
      position: symbols.position,
      targetPosition: symbols.targetPosition ?? null,
      returns: strategyReturns,
      nav: symbols.strategyNav,
      turnover: symbols.turnover,
      costSeries: tradingOutput?.costSeries ?? null,
      grossReturns: tradingOutput?.grossReturns ?? null,
      finalNav: tradingOutput?.finalNav ?? (Array.isArray(symbols.strategyNav) ? symbols.strategyNav[symbols.strategyNav.length - 1] : null),
      finalPosition: tradingOutput?.finalPosition ?? null,
      forcedClose: tradingOutput?.forcedClose ?? null,
      trades: tradingOutput?.trades ?? null,
      tradeGroups: tradingOutput?.tradeGroups ?? null,
      transitions: tradingOutput?.transitions ?? null,
      assetReturns: tradingOutput?.assetReturns ?? null,
      signal: Array.isArray(symbols.signal) ? symbols.signal : null,
      strategyReturnsFinite,
    },
    benchmark: {
      type: config.benchmark?.type ?? (data.benchmarkReturns ? 'PROVIDED' : null),
      returns: benchmarkReturns,
      nav: symbols.benchmarkNav,
      finalNav: Array.isArray(symbols.benchmarkNav) ? symbols.benchmarkNav[symbols.benchmarkNav.length - 1] : null,
    },
    availability: availabilityReport,
    timeDependencyCheck: {
      checked: timeCheck.checked,
      passed: timeCheck.passed,
      usedSymbols: timeCheck.usedSymbols,
      source: timeCheck.source,
      violations: timeCheck.violations.slice(0, options.maxViolations ?? 200),
      violationCount: timeCheck.violations.length,
    },
    certification: cert,
    productionReady,
    confirmationRequired: requiredConfirmationIds,
    unresolvedConfirmations,
    execution: {
      path: 'compiled-ast-deterministic-engine',
      cseCache: runRecord.cseCache,
      activeFieldMapping: { config: compiled.fieldMapping || {}, data: dataFieldMapping },
    },
    runRecord,
    compiled: {
      schemaVersion: compiled.astSchemaVersion,
      astSchemaVersion: compiled.astSchemaVersion,
      definitionLibraryVersion: compiled.definitionLibraryVersion,
      astHash: compiled.astHash,
      configHash: compiled.configHash,
      definitionsHash: compiled.definitionsHash,
      ast: compiled.compiledAst,
      shared: compiled.shared,
      expansionEvidence: compiled.expansionEvidence,
      timeDependencies: compiled.timeDependencies,
      rewriteEvidence: compiled.rewriteEvidence,
      cse: compiled.cse,
      ambiguities: compiled.ambiguities,
      requiredConfirmationIds,
    },
  };
}

export function serializeBacktestPlan(compiled) {
  if (!compiled || !compiled.compiledAst) err('E_BAD_CONFIG', 'serializeBacktestPlan requires compiled plan');
  return JSON.parse(JSON.stringify({
    schemaVersion: compiled.schemaVersion,
    definitionLibraryVersion: compiled.definitionLibraryVersion,
    astSchemaVersion: compiled.astSchemaVersion,
    configId: compiled.configId,
    config: compiled.config,
    normalized: compiled.normalized,
    metricIds: compiled.metricIds,
    tradingAst: compiled.tradingAst,
    positionRegimeAst: compiled.positionRegimeAst,
    benchmarkAst: compiled.benchmarkAst,
    strategyNavAst: compiled.strategyNavAst,
    benchmarkNavAst: compiled.benchmarkNavAst,
    metricAsts: compiled.metricAsts,
    metricVariants: compiled.metricVariants,
    shared: compiled.shared,
    compiledAst: compiled.compiledAst,
    astHash: compiled.astHash,
    configHash: compiled.configHash,
    definitionsHash: compiled.definitionsHash,
    expansionEvidence: compiled.expansionEvidence,
    timeDependencies: compiled.timeDependencies,
    rewriteEvidence: compiled.rewriteEvidence,
    cse: compiled.cse,
    ambiguities: compiled.ambiguities,
    requiredConfirmationIds: compiled.requiredConfirmationIds,
    unresolvedConfirmations: compiled.unresolvedConfirmations,
    fieldMapping: compiled.fieldMapping,
  }));
}
export function deserializeBacktestPlan(serialized) {
  const plan = typeof serialized === 'string' ? JSON.parse(serialized) : serialized;
  if (!plan || typeof plan !== 'object' || !plan.compiledAst) err('E_BAD_DATA', 'invalid serialized backtest plan');
  if (plan.astHash !== hashCanonical(plan.compiledAst)) err('E_BAD_AST_HASH', 'serialized AST hash does not match AST content');
  return plan;
}

export function runBacktest(config, data, options = {}) {
  const payloadData = data ?? config?.data ?? null;
  const compiled = compileBacktestConfig(config, { ...options, data: payloadData });
  return executeBacktest(compiled, payloadData, options);
}
export function runBacktestBatch(configs, data, options = {}) {
  return configs.map((config, index) => ({ index, result: runBacktest(config, data, options) }));
}

export {
  TRADING_SYSTEMS, BENCHMARKS, METRICS, METRIC_BY_ID, METRIC_TEMPLATES, AMBIGUITIES, STRUCTURED_CONTROL_NODES,
  dumpDefinitions, REQUIRED_REGISTRATION_FIELDS, BACKTEST_CONFIG_SCHEMA,
};
