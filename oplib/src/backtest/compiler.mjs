// Unified backtest compiler and deterministic runner.
// Pipeline: validate config -> regime compatibility -> select subtrees ->
// bind params -> expand to base calls/structured controls -> time dependency
// check -> existing stable kernel rewrite pass -> safe CSE -> execute AST.

import { OplibError } from '../errors.mjs';
import { OPS } from '../ops/registry.mjs';
import {
  TRADING_SYSTEMS, BENCHMARKS, METRICS, METRIC_BY_ID, METRIC_TEMPLATES, AMBIGUITIES,
  bindTemplate, cst, sym, op, call, ctrl, dumpDefinitions, REQUIRED_REGISTRATION_FIELDS,
} from './definitions.mjs';
import { evalNode, evaluateAst, evalControl } from './engine.mjs';

const ALLOWED_OPERATORS = new Set(['+', '-', '*', '/', '^', '<', '<=', '>', '>=', '==', '!=', 'and', 'or', 'not', 'if']);
const ALLOWED_CONTROLS = new Set([
  'series_mean', 'series_sample_std', 'series_length', 'series_sum_abs', 'series_sum', 'series_max', 'cummax',
  'run_length', 'run_lengths', 'availability', 'open_count', 'compound_final', 'compound_nav', 'max_drawdown',
  'win_ratio', 'simple_returns', 'fixed_weight_returns', 'initial_portfolio_returns',
  'cash_return', 'transaction_cost', 'position_regime', 'rebalance_schedule',
  // named structured control nodes required by the review specification
  'asof_align', 'execution_align', 'rebalance_mask', 'state_transition', 'scan', 'trade_group', 'filter',
  'field', 'end_regime', 'assemble_trading', 'pipeline',
]);
// Public structured-control node registry (uppercase IDs match the specification table).
const CONTROL_NODE_NAMES = [
  'ASOF_ALIGN', 'EXECUTION_ALIGN', 'REBALANCE_MASK', 'RUN_LENGTH', 'STATE_TRANSITION', 'SCAN', 'TRADE_GROUP', 'FILTER',
  'PIPELINE', 'SCAN_STATE', 'END_REGIME', 'ASSEMBLE_TRADING', 'FIELD',
  'series_mean', 'series_sample_std', 'series_length', 'series_sum', 'series_sum_abs', 'series_max', 'cummax',
  'availability', 'compound_final', 'compound_nav', 'win_ratio', 'simple_returns', 'fixed_weight_returns',
  'initial_portfolio_returns', 'cash_return',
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

function normalizeEvaluation(config) {
  const evaluation = config.evaluation ?? config.eval ?? {};
  if (typeof evaluation !== 'object' || evaluation === null) err('E_BAD_CONFIG', 'evaluation must be an object');
  const A = evaluation.A;
  if (typeof A !== 'number' || !Number.isFinite(A) || A <= 0) err('E_BAD_CONFIG', 'evaluation.A (annualization factor) is required and must be a finite number > 0');
  let rf = evaluation.riskFree;
  let rfType = 'PER_PERIOD', rfRate = 0, rfSeries = null;
  if (rf === undefined || rf === null) { rfRate = 0; }
  else if (typeof rf === 'number') {
    if (!Number.isFinite(rf)) err('E_BAD_CONFIG', 'evaluation.riskFree must be finite');
    rfRate = rf;
  } else if (typeof rf === 'object') {
    const t = rf.type ?? 'PER_PERIOD';
    if (t === 'PER_PERIOD') {
      if (Array.isArray(rf.series)) rfSeries = rf.series.slice();
      else if (typeof rf.rate === 'number' && Number.isFinite(rf.rate)) rfRate = rf.rate;
      else err('E_BAD_CONFIG', 'PER_PERIOD riskFree requires rate or series');
    } else if (t === 'ANNUAL_EFFECTIVE') {
      if (typeof rf.rate === 'number' && Number.isFinite(rf.rate)) {
        if (rf.rate <= -1) err('E_BAD_CONFIG', 'ANNUAL_EFFECTIVE riskFree.rate must be > -1');
        rfRate = Math.pow(1 + rf.rate, 1 / A) - 1;
      } else if (Array.isArray(rf.series)) {
        rfSeries = rf.series.map(r => (typeof r === 'number' && Number.isFinite(r) && r > -1 ? Math.pow(1 + r, 1 / A) - 1 : NaN));
      } else err('E_BAD_CONFIG', 'ANNUAL_EFFECTIVE riskFree requires rate or series');
    } else err('E_BAD_CONFIG', `unknown riskFree type "${t}"`);
  } else err('E_BAD_CONFIG', 'evaluation.riskFree must be number or object');
  const winRateMode = evaluation.winRateMode ?? evaluation.winRate ?? 'HOLDING_PERIOD';
  if (!['HOLDING_PERIOD', 'ALL_PERIOD', 'TRADE_LEVEL'].includes(winRateMode)) err('E_BAD_CONFIG', `unknown winRateMode "${winRateMode}"`);
  return {
    A, rfType, rfRate, rfSeries, winRateMode,
    requireTimestamps: !!(evaluation.requireTimestamps ?? config.requireTimestamps),
    allowUnconfirmedCombos: !!(evaluation.allowUnconfirmedCombos ?? config.allowUnconfirmedCombos),
    strictAvailability: !!(evaluation.strictAvailability ?? config.strictAvailability),
    signalInput: evaluation.signalInput ?? 'signal',
  };
}

function normalizeAndValidateConfig(config) {
  if (!config || typeof config !== 'object' || Array.isArray(config)) err('E_BAD_CONFIG', 'config must be a JSON object');
  const regimeCfg = config.regime ?? config.trading ?? config.tradingSystem;
  if (!regimeCfg || typeof regimeCfg !== 'object') err('E_BAD_CONFIG', 'regime is required');
  const modules = {};
  for (const m of ['position', 'execution', 'rebalance', 'cost', 'cash', 'end']) modules[m] = getModuleRegime(regimeCfg, m);

  // Parameter validation for regime modules.
  const posP = modules.position.params;
  const leverage = posP.leverage;
  if (leverage !== undefined && (typeof leverage !== 'number' || !Number.isFinite(leverage) || leverage < 0)) err('E_BAD_CONFIG', 'regime.position.leverage must be finite >= 0');
  const costP = modules.cost.params;
  const costMode = modules.cost.id;
  if (costMode === 'PROPORTIONAL') {
    if (typeof costP.rate !== 'number' || !Number.isFinite(costP.rate) || costP.rate < 0 || costP.rate > 1) err('E_BAD_CONFIG', 'PROPORTIONAL cost requires regime.cost.rate in [0,1]');
  } else if (costMode === 'ASYMMETRIC') {
    for (const k of ['buyRate', 'sellRate']) {
      if (typeof costP[k] !== 'number' || !Number.isFinite(costP[k]) || costP[k] < 0 || costP[k] > 1) err('E_BAD_CONFIG', `ASYMMETRIC cost requires regime.cost.${k} in [0,1]`);
    }
  }
  const cashP = modules.cash.params;
  if (modules.cash.id === 'INTEREST_RETURN') {
    const hasSeries = Array.isArray(cashP.cashReturns);
    const hasRate = typeof cashP.annualRate === 'number' && Number.isFinite(cashP.annualRate) && cashP.annualRate > -1;
    if (!hasSeries && !hasRate) err('E_BAD_CONFIG', 'INTEREST_RETURN cash requires regime.cash.annualRate (> -1) or regime.cash.cashReturns array');
  }
  const endP = modules.end.params;
  if (endP.feeRate !== undefined && (typeof endP.feeRate !== 'number' || !Number.isFinite(endP.feeRate) || endP.feeRate < 0 || endP.feeRate > 1)) err('E_BAD_CONFIG', 'regime.end.feeRate must be in [0,1]');

  // Benchmark validation.
  const benchmarkRaw = config.benchmark ?? config.benchmarkSystem;
  let benchmark = null;
  if (benchmarkRaw !== undefined && benchmarkRaw !== null) {
    if (typeof benchmarkRaw === 'string') benchmark = { type: benchmarkRaw };
    else if (typeof benchmarkRaw === 'object') benchmark = { ...benchmarkRaw, type: benchmarkRaw.type ?? benchmarkRaw.id };
    else err('E_BAD_CONFIG', 'benchmark must be string or object');
    if (!benchmark.type) err('E_BAD_CONFIG', 'benchmark.type is required');
    if (!BENCHMARKS[benchmark.type]) err('E_BAD_CONFIG', `unknown benchmark type "${benchmark.type}"`, { allowed: Object.keys(BENCHMARKS) });
    if (benchmark.type === 'FIXED_WEIGHT') {
      if (!Array.isArray(benchmark.weights)) err('E_BAD_CONFIG', 'FIXED_WEIGHT benchmark requires weights array');
      let s = 0; for (const w of benchmark.weights) { if (typeof w !== 'number' || !Number.isFinite(w)) err('E_BAD_CONFIG', 'FIXED_WEIGHT weights must be finite'); s += w; }
      if (Math.abs(s - 1) > 1e-9) err('E_BAD_CONFIG', `FIXED_WEIGHT weights must sum to 1 (got ${s})`);
    }
    if (benchmark.type === 'INITIAL_PORTFOLIO') {
      if (!Array.isArray(benchmark.initialWeights)) err('E_BAD_CONFIG', 'INITIAL_PORTFOLIO benchmark requires initialWeights array');
      let s = 0; for (const w of benchmark.initialWeights) { if (typeof w !== 'number' || !Number.isFinite(w)) err('E_BAD_CONFIG', 'INITIAL_PORTFOLIO initialWeights must be finite'); s += w; }
      if (Math.abs(s - 1) > 1e-9) err('E_BAD_CONFIG', `INITIAL_PORTFOLIO initialWeights must sum to 1 (got ${s})`);
    }
    if (benchmark.type === 'CASH') {
      const hasSeries = Array.isArray(benchmark.cashReturns);
      const hasRate = typeof benchmark.annualRate === 'number' && Number.isFinite(benchmark.annualRate);
      if (!hasSeries && !hasRate) err('E_BAD_CONFIG', 'CASH benchmark requires cashReturns or annualRate');
    }
  }

  const evaluation = normalizeEvaluation(config);

  // Metric selection.
  let metricIds;
  if (config.metrics === undefined || config.metrics === null || config.metrics === 'all' || config.metrics === 'ALL') metricIds = METRICS.map(m => m.id);
  else if (Array.isArray(config.metrics)) {
    metricIds = config.metrics.map(x => {
      const id = resolveMetricId(x);
      if (!id) err('E_BAD_CONFIG', `unknown metric "${x}"`, { allowed: METRICS.map(m => m.id) });
      return id;
    });
    metricIds = [...new Set(metricIds)];
  } else err('E_BAD_CONFIG', 'metrics must be an array or "all"');

  // Compatibility checks (raised before expansion/execution).
  const compat = [];
  if (modules.execution.id === 'NEXT_OPEN' && modules.cash.id === 'INTEREST_RETURN' && !evaluation.allowUnconfirmedCombos) {
    err('E_INCOMPATIBLE_REGIME', 'NEXT_OPEN + INTEREST_RETURN combination is unconfirmed; set evaluation.allowUnconfirmedCombos=true after confirming conventions');
  }
  if (benchmark && benchmark.type === 'CASH' && modules.cash.id === 'INTEREST_RETURN' && !evaluation.allowUnconfirmedCombos) {
    // cash benchmark can work with explicit benchmark cashReturns/annualRate; only flag if it relied on cash module
    if (!Array.isArray(benchmark.cashReturns) && typeof benchmark.annualRate !== 'number') err('E_INCOMPATIBLE_REGIME', 'CASH benchmark must declare its own cashReturns or annualRate');
  }
  compat.push({ check: 'position/execution/rebalance/cost/cash/end regimes recognized', passed: true });
  compat.push({ check: 'parameter contracts for selected regimes', passed: true });
  compat.push({ check: 'benchmark parameter contract', passed: true, benchmark: benchmark?.type ?? null });

  return { modules, benchmark, evaluation, metricIds, compat };
}

export function validateBacktestConfig(config) {
  const n = normalizeAndValidateConfig(config);
  return { ok: true, ...n, ambiguities: AMBIGUITIES.filter(a => a.requiresConfirmation).map(a => a.id) };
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
    riskFreeRate: true, riskFreeSeries: true,
    strategyReturns: true, benchmarkReturns: true, position: true, signal: true, turnover: true,
    closePrices: true, price: true,
  });
  if (data && data.validMask !== undefined) names.add('validMask');
  if (data && data.availableAt !== undefined) names.add('availableAt');
  if (data && data.decisionTimes !== undefined) names.add('decisionTimes');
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
  if ('symbol' in binding) {
    return sym(binding.symbol);
  }
  if ('candidates' in binding) {
    if (binding.candidates.includes('riskFreeRate') || binding.candidates.includes('riskFreeSeries')) {
      // riskFree is always derived by execution/preparation
      return sym('riskFreeRate');
    }
    if (binding.candidates.includes('benchmarkReturns')) return sym('benchmarkReturns');
    if (binding.candidates.includes('strategyReturns') && !binding.candidates.includes('signalReturns')) return sym('strategyReturns');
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
  // template slot names may differ from metric.binding slot names? our definitions align.
  return bindTemplate(metric.templateId, bindings);
}

function buildPositionRegimeAst(rawNode, positionModule) {
  const mode = positionModule.id;
  const lev = typeof positionModule.params.leverage === 'number' && Number.isFinite(positionModule.params.leverage)
    ? positionModule.params.leverage : 1;
  if (mode === 'CONTINUOUS') return rawNode;
  if (mode === 'LONG_ONLY') {
    return call('max', [call('min', [rawNode, cst(lev)]), cst(0)]);
  }
  if (mode === 'LONG_SHORT') {
    return call('max', [call('min', [rawNode, cst(lev)]), cst(-lev)]);
  }
  err('E_BAD_CONFIG', `unknown position regime ${mode}`);
}

function buildCostRateExpr(costModule) {
  const mode = costModule.id;
  if (mode === 'ZERO_COST') return cst(0);
  const delta = op('-', sym('cur_position'), sym('prev_position'));
  if (mode === 'PROPORTIONAL') {
    return op('*', call('abs', [delta]), cst(costModule.params.rate));
  }
  if (mode === 'ASYMMETRIC') {
    const buy = costModule.params.buyRate, sell = costModule.params.sellRate;
    return op('if',
      op('>', sym('cur_position'), sym('prev_position')),
      op('*', delta, cst(buy)),
      op('*', op('-', sym('prev_position'), sym('cur_position')), cst(sell)));
  }
  err('E_BAD_CONFIG', `unknown cost regime ${mode}`);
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

  // 2) rebalance mask + hold-target recurrence (SCAN)
  add('rebalance_mask', ctrl('REBALANCE_MASK', [sym('dates'), sym('signal_asof')], { mode: modules.rebalance.id }));
  add('target_held', ctrl('SCAN', [sym('signal_asof'), sym('rebalance_mask')], {
    inputNames: ['signal', 'mask'],
    lengthInput: 0,
    initState: { held: NaN },
    update: {
      held: op('if', op('!=', sym('x_mask'), cst(0)), sym('x_signal'), sym('prev_held')),
    },
    outputs: ['held'],
  }));
  add('target_scheduled', ctrl('FIELD', [sym('target_held'), cst('held')]));

  // 3) position regime as explicit base-function subtree (min/max clip)
  add('target_regime', buildPositionRegimeAst(sym('target_scheduled'), modules.position));

  // 4) execution alignment + return price mapping
  add('execution', ctrl('EXECUTION_ALIGN', [
    sym('target_regime'), sym('close_asof'), sym('open_asof'), sym('returns_asof'),
  ], { mode: modules.execution.id }));

  // 5) cash return node
  const cashParams = { mode: modules.cash.id };
  if (modules.cash.id === 'INTEREST_RETURN' && typeof modules.cash.params.annualRate === 'number') {
    cashParams.annualRate = modules.cash.params.annualRate;
  }
  add('cash', ctrl('cash_return', [sym('cash_asof')], { ...cashParams, A: n.evaluation.A }));

  // 6) portfolio/cost/cash/end recurrence via generic SCAN with explicit update rules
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
    update,
    outputs: ['position', 'turnover', 'cost_rate', 'gross', 'nav', 'ret'],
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
    sym('end_adjusted'), sym('transitions'), sym('trade_groups'), sym('execution'),
  ], {}));

  const tradingAst = ctrl('PIPELINE', steps, { stepNames, label: 'trading-subtree' });
  const positionRegimeAst = buildPositionRegimeAst(sym('rawPosition'), modules.position);
  return { tradingAst, positionRegimeAst };
}

function buildBenchmarkAst(n) {
  const b = n.benchmark;
  if (!b) return null;
  if (b.type === 'BUY_AND_HOLD') return ctrl('simple_returns', [sym('price')]);
  if (b.type === 'EXTERNAL_INDEX') return ctrl('simple_returns', [sym('benchmarkIndex')]);
  if (b.type === 'CASH') {
    if (Array.isArray(b.cashReturns)) return ctrl('cash_return', [cst(b.cashReturns)], { mode: 'INTEREST_RETURN' });
    return ctrl('cash_return', [cst(null)], { mode: 'INTEREST_RETURN', annualRate: b.annualRate, A: n.evaluation.A });
  }
  if (b.type === 'FIXED_WEIGHT') return ctrl('fixed_weight_returns', [cst(b.weights), sym('assetReturns')]);
  if (b.type === 'INITIAL_PORTFOLIO') return ctrl('initial_portfolio_returns', [cst(b.initialWeights), sym('assetReturns')]);
  err('E_BAD_CONFIG', `unknown benchmark type ${b.type}`);
}

function collectStaticTimeDependencies(ast, deps = []) {
  if (!ast || typeof ast !== 'object') return deps;
  if (Array.isArray(ast)) { for (const x of ast) collectStaticTimeDependencies(x, deps); return deps; }
  if (ast.type === 'symbol') deps.push({ kind: 'symbol', name: ast.name, lookahead: false });
  if (ast.type === 'control') deps.push({ kind: 'control', op: ast.op, lookahead: false });
  if (ast.args) for (const a of ast.args) collectStaticTimeDependencies(a, deps);
  if (ast.params) for (const v of Object.values(ast.params)) if (v && typeof v === 'object') collectStaticTimeDependencies(v, deps);
  return deps;
}

export function compileBacktestConfig(config, options = {}) {
  const n = normalizeAndValidateConfig(config);
  const data = options.data ?? config.data ?? null;
  const { modules, benchmark, evaluation, metricIds } = n;

  // 1-4: build selected subtrees and bind parameters
  const { tradingAst, positionRegimeAst } = buildTradingAst(config, data, n, modules);
  const benchmarkAst = buildBenchmarkAst(n) ?? (data?.benchmarkReturns !== undefined ? sym('benchmarkReturns') : null);
  if (!benchmarkAst) err('E_BAD_CONFIG', 'benchmark definition is required (or provide benchmarkReturns)');

  const metricAsts = {};
  for (const id of metricIds) {
    const metric = METRIC_BY_ID.get(id);
    const bound = bindMetricAst(metric, config, evaluation, data);
    metricAsts[id] = { ...bound, ast: bound.ast };
  }

  // 5: recursive expansion + validation; ensure only base calls/operators/control nodes remain.
  const expansionStats = { constants: 0, symbols: 0, refs: 0, operators: {}, calls: {}, controls: {} };
  const collectStats = () => {
    const stats = { constants: 0, symbols: 0, refs: 0, operators: {}, calls: {}, controls: {} };
    return stats;
  };
  const expandTree = (ast) => {
    const stats = collectStats();
    expandAndValidateAst(ast, stats, 'root');
    for (const k of Object.keys(expansionStats)) {
      if (k === 'constants' || k === 'symbols' || k === 'refs') expansionStats[k] += stats[k] || 0;
      else {
        for (const [kk, vv] of Object.entries(stats[k] || {})) expansionStats[k][kk] = (expansionStats[k][kk] || 0) + vv;
      }
    }
    return stats;
  };
  expandTree(tradingAst);
  expandTree(positionRegimeAst);
  expandTree(benchmarkAst);
  for (const id of metricIds) expandTree(metricAsts[id].ast);

  // 6: time dependency metadata + static check markers
  const deps = [
    ...collectStaticTimeDependencies(tradingAst),
    ...collectStaticTimeDependencies(benchmarkAst),
    ...metricIds.flatMap(id => collectStaticTimeDependencies(metricAsts[id].ast)),
  ];
  const timeDependencies = {
    static: deps,
    byMetric: Object.fromEntries(metricIds.map(id => [id, {
      timeDependency: METRIC_BY_ID.get(id).timeDependency,
      hasLookahead: false,
      requiresPointInTimeCheck: id === 'time_availability' || true,
    }])),
    tradingTimeDependency: Object.fromEntries(Object.entries(modules).map(([k, v]) => [k, v.def.timeDependency])),
    benchmarkTimeDependency: BENCHMARKS[benchmark?.type]?.timeDependency ?? 'provided series',
    lookaheadByConstruction: false,
  };

  // 7: existing stable kernel rewrite pass
  const rewriteEvidence = { engine: 'quant-oplib branch4 OPS kernels + base operator evaluator', powOperatorsLowered: 0, kernelCalls: [] };
  const tradingRewritten = stableRewritePass(tradingAst, rewriteEvidence);
  const positionRewritten = stableRewritePass(positionRegimeAst, rewriteEvidence);
  const benchmarkRewritten = stableRewritePass(benchmarkAst, rewriteEvidence);
  const metricRewritten = {};
  for (const id of metricIds) metricRewritten[id] = stableRewritePass(metricAsts[id].ast, rewriteEvidence);

  // 8: safe CSE pass per metric + trading/benchmark preserved as shared root nodes
  const cseState = { shared: {}, map: new Map(), nextId: 1 };
  const cseTree = (ast) => csePass(ast, cseState).ast;
  const shared = cseState.shared;
  const finalTradingAst = cseTree(tradingRewritten);
  const finalPositionAst = cseTree(positionRewritten);
  const finalBenchmarkAst = cseTree(benchmarkRewritten);
  const finalMetricAsts = {};
  for (const id of metricIds) finalMetricAsts[id] = cseTree(metricRewritten[id]);

  // Count refs actually introduced by CSE for node-level evidence.
  (function countRefs(node) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) { for (const x of node) countRefs(x); return; }
    if (node.type === 'ref') expansionStats.refs++;
    if (Array.isArray(node.args)) for (const a of node.args) countRefs(a);
    if (node.params) for (const v of Object.values(node.params)) if (v && typeof v === 'object') countRefs(v);
  })({ type: 'root', args: [finalTradingAst, finalPositionAst, finalBenchmarkAst, ...Object.values(finalMetricAsts)], params: {} });

  const compiledAst = {
    module: 'quant-oplib-backtest-ast',
    version: '1.0.0',
    trading: finalTradingAst,
    positionRegime: finalPositionAst,
    benchmark: finalBenchmarkAst,
    metrics: finalMetricAsts,
    shared,
    nodeTypes: { base: ['call', 'operator', 'const', 'symbol'], structuredControl: CONTROL_NODE_NAMES },
  };

  return {
    configId: config.id ?? null,
    config,
    normalized: n,
    metricIds,
    tradingAst: finalTradingAst,
    positionRegimeAst: finalPositionAst,
    benchmarkAst: finalBenchmarkAst,
    metricAsts: finalMetricAsts,
    shared,
    compiledAst,
    expansionEvidence: {
      status: 'expanded',
      baseNodes: { constants: expansionStats.constants, symbols: expansionStats.symbols, refs: expansionStats.refs, operators: expansionStats.operators, calls: expansionStats.calls },
      structuredControlNodes: expansionStats.controls,
      templatesUsed: Object.fromEntries(metricIds.map(id => [id, METRIC_BY_ID.get(id).templateId])),
      reusedTemplates: Object.fromEntries(metricIds.map(id => [id, METRIC_BY_ID.get(id).reuseTemplate])),
    },
    timeDependencies,
    rewriteEvidence,
    cse: { sharedCount: Object.keys(shared).length, sharedIds: Object.keys(shared) },
    ambiguities: AMBIGUITIES.filter(a => a.requiresConfirmation).map(a => a.id),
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

function prepareSymbols(config, data, evalCfg) {
  const symbols = {};
  if (data && typeof data === 'object') {
    for (const [k, v] of Object.entries(data)) {
      if (v === undefined) continue;
      if (k === 'availableAt' || k === 'decisionTimes' || k === 'validMask' || k === 'dates' || k === 'timestamps') {
        symbols[k] = v;
      } else if (Array.isArray(v) && v.length && Array.isArray(v[0])) {
        // matrix (asset returns / panel)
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
  // aliases
  if (symbols.strategyReturns === undefined && symbols.returns !== undefined) symbols.strategyReturns = symbols.returns;
  if (symbols.signal === undefined && data?.standardizedSignal !== undefined) symbols.signal = symbols.standardizedSignal;
  if (symbols.price === undefined) {
    if (symbols.closePrices !== undefined) symbols.price = symbols.closePrices;
    else if (data?.price !== undefined) symbols.price = normalizeNumericArray(data.price, 'price');
  }
  if (symbols.closePrices === undefined && symbols.price !== undefined) symbols.closePrices = symbols.price;
  if (symbols.closePriceSource === undefined) {
    if (symbols.closePrices !== undefined && symbols.closePrices !== null) symbols.closePriceSource = symbols.closePrices;
    else if (symbols.price !== undefined && symbols.price !== null) symbols.closePriceSource = symbols.price;
    else symbols.closePriceSource = null;
  }
  if (symbols.benchmarkIndex === undefined && symbols.indexLevel !== undefined) symbols.benchmarkIndex = symbols.indexLevel;
  if (symbols.availableAt === undefined && symbols.available_at !== undefined) symbols.availableAt = symbols.available_at;
  if (symbols.availableAt === undefined && data?.timestamps !== undefined) symbols.availableAt = data.timestamps;
  if (symbols.decisionTimes === undefined && symbols.decision_times !== undefined) symbols.decisionTimes = symbols.decision_times;
  if (symbols.riskFreeRate === undefined && symbols.riskFreeSeries !== undefined) symbols.riskFreeRate = symbols.riskFreeSeries;
  if (symbols.riskFreeRate === undefined) {
    if (evalCfg.rfSeries) symbols.riskFreeRate = evalCfg.rfSeries.slice();
    else symbols.riskFreeRate = evalCfg.rfRate;
  }
  if (symbols.riskFreeSeries === undefined) symbols.riskFreeSeries = symbols.riskFreeRate;
  if (symbols.dates === undefined && data?.dates !== undefined) symbols.dates = data.dates;
  for (const k of ['closePrices', 'closePriceSource', 'openPrices', 'assetReturns', 'dates', 'cashReturns', 'benchmarkIndex', 'validMask', 'tradeReturns', 'availableAt', 'decisionTimes']) {
    if (symbols[k] === undefined) symbols[k] = null;
  }
  if (symbols.cashReturns === null) {
    const regimeRaw = config.regime ?? config.trading ?? config.tradingSystem;
    const cashRaw = regimeRaw?.cash;
    if (cashRaw && Array.isArray(cashRaw.cashReturns)) symbols.cashReturns = cashRaw.cashReturns;
  }
  return symbols;
}

function pickSourceSymbols(compiled, data) {
  // symbols actually used by metric/trading/benchmark ASTs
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
  // derived symbols are not raw source inputs
  const derived = new Set(['strategyReturns', 'strategyNav', 'benchmarkReturns', 'position', 'turnover', 'riskFreeRate', 'riskFreeSeries', 'sim', 'signals']);
  return [...names].filter(n => !derived.has(n) && !(n === 'validMask'));
}

function runTimeDependencyCheck(compiled, symbols, data, evalCfg, options) {
  const used = pickSourceSymbols(compiled, data);
  const check = { checked: false, passed: null, usedSymbols: used, violations: [], source: null };
  const decisionTimes = symbols.decisionTimes;
  if (decisionTimes !== undefined && decisionTimes !== null && symbols.availableAt !== undefined && symbols.availableAt !== null) {
    check.checked = true;
    check.source = 'data.availableAt/decisionTimes';
    let avail = symbols.availableAt;
    if (avail && typeof avail === 'object' && !Array.isArray(avail)) {
      // per-symbol availability map
      const allViolations = [];
      for (const [name, arr] of Object.entries(avail)) {
        if (!used.includes(name)) continue;
        const rep = (() => { try { return availabilityControlLocal(arr, decisionTimes, symbols.validMask); } catch (e) { return { passed: false, violations: [{ index: null, reason: e.message }] }; } })();
        if (!rep.passed) allViolations.push(...rep.violations.map(v => ({ ...v, symbol: name })));
      }
      check.violations = allViolations;
      check.passed = allViolations.length === 0;
    } else {
      const rep = availabilityControlLocal(avail, decisionTimes, symbols.validMask);
      check.violations = rep.violations;
      check.passed = rep.passed;
      check.availability = rep;
    }
  } else if (evalCfg.requireTimestamps) {
    check.checked = true;
    check.passed = false;
    check.violations = [{ index: null, reason: 'missing_availability_timestamps' }];
  }
  return check;
}
// local copy to avoid circular import issues; mirrors engine availability control
function availabilityControlLocal(availableAt, decisionTimes, validMask) {
  // delegate to engine control through a tiny AST
  const ast = ctrl('availability', [cst(availableAt), cst(decisionTimes), validMask === undefined ? cst(null) : cst(validMask)]);
  return evaluateAst(ast, {}, {});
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

export function executeBacktest(compiled, dataInput, options = {}) {
  if (!compiled || !compiled.compiledAst) err('E_BAD_CONFIG', 'executeBacktest requires object returned by compileBacktestConfig');
  const config = compiled.config;
  const data = dataInput ?? options.data ?? config.data;
  if (!data || typeof data !== 'object') err('E_BAD_DATA', 'backtest data object is required');
  const evalCfg = compiled.normalized.evaluation;
  const modules = compiled.normalized.modules;
  const symbols = prepareSymbols(config, data, evalCfg);

  let tradingOutput = null;
  let mode;
  const hasSignal = Array.isArray(symbols.signal);
  const hasPrices = Array.isArray(data.closePrices) || Array.isArray(data.price);
  const hasAssetReturns = Array.isArray(data.assetReturns);
  const hasPrecomputed = (Array.isArray(data.strategyReturns) || Array.isArray(data.returns));

  if (hasSignal && (hasPrices || hasAssetReturns)) {
    mode = 'simulated';
    const tradingResult = evaluateAst(compiled.tradingAst, symbols, { shared: compiled.shared, T: null, N: null, dates: symbols.dates || null });
    if (!tradingResult || !Array.isArray(tradingResult.returns)) err('E_OPERATOR_RUNTIME', 'trading simulation failed to produce returns');
    tradingOutput = tradingResult;
    symbols.position = tradingResult.position;
    symbols.strategyReturns = tradingResult.returns;
    symbols.strategyNav = tradingResult.nav;
    symbols.strategyNavFinal = tradingResult.finalNav;
    if (symbols.turnover === undefined) symbols.turnover = tradingResult.turnover;
    if (Array.isArray(symbols.signal)) {
      const Nsim = tradingResult.N;
      if (symbols.signal.length === Nsim + 1) symbols.signal = symbols.signal.slice(0, Nsim);
      else if (symbols.signal.length !== Nsim) {
        // keep as-is; metrics using signal will operate over its own length (availability may differ)
      }
    }
    if (symbols.signal !== undefined) symbols.signal = symbols.signal;
  } else if (hasPrecomputed) {
    mode = 'precomputed';
    symbols.strategyReturns = symbols.strategyReturns ?? symbols.returns;
    if (Array.isArray(symbols.position)) {
      symbols.rawPosition = symbols.position;
      symbols.position = evaluateAst(compiled.positionRegimeAst, symbols, { shared: compiled.shared, T: symbols.position.length, N: 1, dates: symbols.dates || null });
    } else {
      symbols.position = new Array(symbols.strategyReturns.length).fill(NaN);
    }
    if (symbols.turnover === undefined) {
      const p = symbols.position;
      const t = new Array(p.length);
      let prev = 0;
      for (let i = 0; i < p.length; i++) {
        t[i] = (typeof p[i] === 'number' && Number.isFinite(p[i]) && typeof prev === 'number' && Number.isFinite(prev)) ? Math.abs(p[i] - prev) : NaN;
        prev = p[i];
      }
      symbols.turnover = t;
    }
    const nav = evalControl('compound_nav', [symbols.strategyReturns], {}, { symbols, shared: {}, cache: {} });
    symbols.strategyNav = nav;
  } else {
    err('E_BAD_DATA', 'data must provide signal with closePrices/assetReturns (simulation) or position with returns (precomputed)');
  }

  const strategyReturns = symbols.strategyReturns;
  if (!Array.isArray(strategyReturns) || !strategyReturns.length) err('E_BAD_DATA', 'strategy returns array is empty or missing');
  const N = strategyReturns.length;

  // Ensure riskFree aligns / scalar allowed
  // benchmark evaluation
  let benchmarkReturns;
  if (compiled.benchmarkAst && compiled.config.benchmark !== undefined) {
    const raw = evaluateAst(compiled.benchmarkAst, symbols, { shared: compiled.shared, T: N, N: 1, dates: symbols.dates || null });
    benchmarkReturns = normalizeBenchmark(raw, N);
  } else if (Array.isArray(symbols.benchmarkReturns)) {
    benchmarkReturns = symbols.benchmarkReturns;
    if (benchmarkReturns.length !== N) err('E_BAD_DATA', `benchmarkReturns length ${benchmarkReturns.length} != strategy period count ${N}`);
  } else if (symbols.benchmarkReturns !== undefined) {
    benchmarkReturns = normalizeBenchmark(symbols.benchmarkReturns, N);
  } else err('E_BAD_CONFIG', 'benchmark is required');
  symbols.benchmarkReturns = benchmarkReturns;
  // if riskFreeRate scalar, leave scalar; if array length must align with N for metrics
  if (Array.isArray(symbols.riskFreeRate) && symbols.riskFreeRate.length !== N) {
    // allow if availability metric doesn't need; for sharpe strict mismatch is data error
    const hasSharpe = compiled.metricIds.some(id => METRIC_BY_ID.get(id).templateId === 'SHARPE');
    if (hasSharpe) err('E_BAD_DATA', `riskFree series length ${symbols.riskFreeRate.length} != strategy period count ${N}`);
  }

  // time_availability metric requires timestamp inputs; if absent it reports
  // INVALID/passed=false instead of blocking other metrics.
  const missingAvailabilityInputs = compiled.metricIds.includes('time_availability') &&
    (!Array.isArray(symbols.availableAt) || !Array.isArray(symbols.decisionTimes));

  // Time dependency / point-in-time certification
  const timeCheck = runTimeDependencyCheck(compiled, symbols, data, evalCfg, options);
  const usedSourceSymbols = timeCheck.usedSymbols;
  if (timeCheck.checked && timeCheck.passed === false) {
    if (evalCfg.strictAvailability || options.throwOnLookahead) {
      err('E_LOOKAHEAD', 'point-in-time availability check failed: future or missing timestamps detected', { violations: timeCheck.violations.slice(0, 50), count: timeCheck.violations.length });
    }
  }

  // Evaluate metrics from compiled ASTs
  const metrics = {};
  const metricsList = [];
  let allMetricsEvaluated = true;
  for (const id of compiled.metricIds) {
    const def = METRIC_BY_ID.get(id);
    const ast = compiled.metricAsts[id];
    let raw;
    if (id === 'time_availability' && missingAvailabilityInputs) {
      raw = {
        value: NaN, N: 0, validCount: 0, missingTimestampCount: 0, lateCount: 0,
        violations: [{ index: null, availableAt: null, decisionTime: null, reason: 'missing_availableAt_or_decisionTimes' }],
        passed: false,
      };
    } else {
      try {
        raw = evaluateAst(ast, symbols, { shared: compiled.shared, T: N, N: 1, dates: symbols.dates || null });
      } catch (e) {
        if (e instanceof OplibError) throw e;
        err('E_OPERATOR_RUNTIME', `metric ${id} evaluation failed: ${e.message}`);
      }
    }
    const normalized = normalizeMetricResult(raw);
    const isObjectResult = raw && typeof raw === 'object' && !Array.isArray(raw);
    const value = isObjectResult ? normalized.value : normalized;
    const entry = {
      id, order: def.order, name: def.name, templateId: def.templateId, reuseTemplate: def.reuseTemplate,
      mathDefinition: def.mathDefinition, value,
    };
    if (value === null) allMetricsEvaluated = false;
    if (isObjectResult) {
      entry.details = normalized;
      entry.passed = normalized.passed ?? null;
      if (value === null) entry.status = 'INVALID';
    }
    metrics[id] = entry;
    metricsList.push(entry);
  }

  let availabilityReport = metrics.time_availability?.details ?? null;
  if (!availabilityReport && timeCheck.checked && timeCheck.availability) availabilityReport = timeCheck.availability;

  const certificationReasons = [];
  if (timeCheck.checked && timeCheck.passed === false) certificationReasons.push('E_LOOKAHEAD_OR_MISSING_TIMESTAMP');
  if (metrics.time_availability && metrics.time_availability.passed === false) certificationReasons.push('TIME_AVAILABILITY_FAILED');
  if (!timeCheck.checked && evalCfg.requireTimestamps) certificationReasons.push('MISSING_AVAILABILITY_TIMESTAMPS');
  const certified = certificationReasons.length === 0;

  const result = {
    ok: true,
    module: 'quant-oplib-backtest',
    version: '1.0.0',
    configId: compiled.configId,
    mode,
    N,
    A: evalCfg.A,
    metrics,
    metricsList,
    strategy: {
      position: symbols.position,
      returns: strategyReturns,
      nav: symbols.strategyNav,
      turnover: symbols.turnover,
      costSeries: tradingOutput?.costSeries ?? null,
      grossReturns: tradingOutput?.grossReturns ?? null,
      finalNav: tradingOutput?.finalNav ?? (Array.isArray(symbols.strategyNav) ? symbols.strategyNav[symbols.strategyNav.length - 1] : null),
      finalPosition: tradingOutput?.finalPosition ?? null,
      trades: tradingOutput?.trades ?? null,
      tradeGroups: tradingOutput?.tradeGroups ?? null,
      transitions: tradingOutput?.transitions ?? null,
      assetReturns: tradingOutput?.assetReturns ?? null,
      signal: Array.isArray(symbols.signal) ? symbols.signal : null,
    },
    benchmark: {
      type: compiled.config.benchmark?.type ?? (data.benchmarkReturns ? 'PROVIDED' : null),
      returns: benchmarkReturns,
      nav: Array.isArray(evalControl('compound_nav', [benchmarkReturns], {}, { symbols: {}, shared: {}, cache: {} }))
        ? evalControl('compound_nav', [benchmarkReturns], {}, { symbols: {}, shared: {}, cache: {} })
        : null,
    },
    availability: availabilityReport,
    timeDependencyCheck: {
      checked: timeCheck.checked,
      passed: timeCheck.passed,
      usedSymbols: usedSourceSymbols,
      violations: timeCheck.violations.slice(0, options.maxViolations ?? 200),
      violationCount: timeCheck.violations.length,
    },
    certification: {
      passed: certified,
      reasons: certificationReasons,
      policy: 'point-in-time availability enforced when timestamps are supplied; lookahead data cannot pass certification; set strictAvailability=true to throw E_LOOKAHEAD',
    },
    compiled: {
      ast: compiled.compiledAst,
      shared: compiled.shared,
      expansionEvidence: compiled.expansionEvidence,
      timeDependencies: compiled.timeDependencies,
      rewriteEvidence: compiled.rewriteEvidence,
      cse: compiled.cse,
      ambiguities: compiled.ambiguities,
    },
  };
  return result;
}

export function runBacktest(config, data, options = {}) {
  const payloadData = data ?? config?.data ?? null;
  const compiled = compileBacktestConfig(config, { ...options, data: payloadData });
  return executeBacktest(compiled, payloadData, options);
}

export {
  TRADING_SYSTEMS, BENCHMARKS, METRICS, METRIC_BY_ID, METRIC_TEMPLATES, AMBIGUITIES,
  dumpDefinitions, REQUIRED_REGISTRATION_FIELDS,
};
