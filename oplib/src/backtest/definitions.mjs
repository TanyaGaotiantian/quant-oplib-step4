// Unified backtest mathematical definition library.
//
// This module is the single source of truth for:
//   - trading-system regimes (position / execution / rebalance / cost / cash / end),
//   - benchmark return definitions,
//   - the register of all 16 evaluation metrics and their reusable AST templates.
//
// Every registered item carries: mathematical definition, input/output types,
// parameter contract, time dependency, applicability, boundary handling and a
// machine-readable executable AST expansion rule.  The compiler and production
// engine consume the AST templates below directly; no separate hard-coded
// formula implementation is used for production metric values.
//
// Definitions that are not fully specified by Step-1 or the formula sheets are
// collected in AMBIGUITIES and expressed as explicit parameters/options instead
// of being silently fixed inside the engine.

export const DEFINITION_LIBRARY_VERSION = '1.0.0';
export const AST_SCHEMA_VERSION = '1.0.0';
export const REQUIRED_REGISTRATION_FIELDS = [
  'id', 'name', 'mathDefinition', 'inputTypes', 'outputTypes', 'parameterContract',
  'timeDependency', 'timeIndexRule', 'dataAvailabilityRule', 'applicability',
  'boundaryRule', 'astRule', 'definitionSource', 'version', 'requiresConfirmation',
];

// ---------- AST node builders (plain JSON; deterministic serialization) ----------
export const cst = (value) => ({ type: 'const', value });
export const sym = (name) => ({ type: 'symbol', name });
export const slot = (name) => ({ type: 'slot', name });
export const op = (name, ...args) => ({ type: 'operator', op: name, args: args.length === 1 && Array.isArray(args[0]) ? args[0] : args });
export const call = (name, ...args) => ({ type: 'call', name, args: args.length === 1 && Array.isArray(args[0]) ? args[0] : args });
export const ctrl = (opName, ...rest) => { let args = [], params = {}; if (Array.isArray(rest[0])) { args = rest[0]; if (rest[1] !== undefined) params = rest[1]; } else { const last = rest[rest.length-1]; if (last && typeof last === 'object' && !Array.isArray(last) && !last.type && rest.length) { params = last; args = rest.slice(0,-1); } else args = rest; } return { type: 'control', op: opName, args, params }; };

// ---------- Reusable executable AST templates ----------
// Templates are parameterized with `slot` nodes and bound by bindTemplate().
// Base arithmetic/comparison nodes and existing quant-oplib calls are combined
// with structured control nodes (series reductions, recursion, segmentation,
// availability checks).
// Shared NAV recursion node used for unified intermediate `strategyNav` and
// `benchmarkNav` (V_0=1, V_t=V_{t-1}*(1+r_t)). It is a generic SCAN recurrence
// with explicit AST update expression, not a hidden metric-specific function.
export function navScanNode(returnsNode) {
  const scan = ctrl('SCAN', [returnsNode], {
    inputNames: ['r'],
    inputTypes: { r: 'per-period simple return' },
    lengthInput: 0,
    initState: { nav: 1 },
    stateNames: ['nav'],
    update: { nav: op('*', sym('prev_nav'), op('+', cst(1), sym('x_r'))) },
    updateOrder: ['nav'],
    outputs: ['nav'],
    includeInitial: true,
    abortRule: 'non-finite input propagates NaN through the recurrence; no silent fill',
    stopOnNonFinite: false,
  });
  return ctrl('FIELD', [scan, cst('nav')]);
}

// SHARPE decomposed into base arithmetic + generic reductions over OPS kernel sqrt:
// mean = sum(e)/N; sample_var = sum((e-mean)^2)/(N-1); sample_std = sqrt(sample_var).
const sharpeAst = (() => {
  const e = op('-', slot('returns'), slot('riskFree'));
  const n = ctrl('series_length', [e]);
  const mean = op('/', ctrl('series_sum', [e]), ctrl('series_length', [e]));
  const centered = op('-', e, mean);
  const variance = op('/', ctrl('series_sum', [op('*', centered, centered)]), op('-', ctrl('series_length', [e]), cst(1)));
  const std = call('sqrt', [variance]);
  return op('*', call('sqrt', [slot('A')]), op('/', mean, std));
})();
const winHoldingAst = (() => {
  const held = ctrl('FILTER', [slot('returns'), slot('position')]);
  return op('/',
    ctrl('series_sum', [op('>', ctrl('FILTER', [slot('returns'), slot('position')]), cst(0))]),
    ctrl('series_length', [held]));
})();
const winAllAst = op('/',
  ctrl('series_sum', [op('>', slot('returns'), cst(0))]),
  ctrl('series_length', [slot('returns')]));
const winTradeAst = op('/',
  ctrl('series_sum', [op('>', slot('tradeReturns'), cst(0))]),
  ctrl('series_length', [slot('tradeReturns')]));

export const METRIC_TEMPLATES = {
  SHARPE: {
    id: 'SHARPE',
    source: '⑤ 16项评价指标 ①夏普 / ⑬夏普比率 / ⑭基准夏普比率',
    mathDefinition: 'SR = sqrt(A) * Mean(r_t - r_f,t) / Std(r_t - r_f,t), 样本标准差 ddof=1',
    parameters: { returns: '收益序列 r_t', riskFree: '单期无风险收益 r_f,t（可为标量或等长序列）', A: '年化系数（每年期数）' },
    ast: sharpeAst,
    baseNodesUsed: ['call:sqrt', 'operator:+/-/*/', 'const:1'],
    controlNodesUsed: ['series_sum', 'series_length'],
    expansionRule: 'e=returns-riskFree; mean=sum(e)/N via series_sum/series_length; sample_var=sum((e-mean)^2)/(N-1); sample_std=sqrt(sample_var) via existing sqrt kernel; SR=sqrt(A)*mean/std. No hidden series_sample_std business function.',
  },
  NONZERO_RATIO: {
    id: 'NONZERO_RATIO',
    source: '②非零占比 / ⑦持仓占比',
    mathDefinition: 'P = (1/N) * sum_{t=1..N} 1(x_t != 0)',
    parameters: { x: '序列（标准化交易信号或持仓权重 w_t）' },
    ast: op('/', ctrl('series_sum', [op('if', op('!=', slot('x'), cst(0)), cst(1), cst(0))]), ctrl('series_length', [slot('x')])),
    baseNodesUsed: ['operator:!=/if/', 'const:0/1'],
    controlNodesUsed: ['series_sum', 'series_length'],
    expansionRule: 'Indicator 1(x_t != 0) via base != and if; mean via sum/count using series_sum and series_length; missing input propagates NaN (not treated as zero).',
  },
  MEAN_RUN_LENGTH: {
    id: 'MEAN_RUN_LENGTH',
    source: '③信号平均持续期 / ⑤平均持仓周期（含空仓段） / ⑥平均持仓周期（仅有仓位段） / 4.2.1连续区间分段',
    mathDefinition: '将指示序列 seq 划分为极大连续段，段长 L_1..L_K；D = (1/K) * sum L_j',
    parameters: { seq: '指示序列（1或0；或由原始序列派生）', includeZero: '是否包含空仓段（0段）' },
    ast: op('/', ctrl('series_sum', [ctrl('RUN_LENGTH', [slot('seq')], { includeZero: slot('includeZero') })]), ctrl('series_length', [ctrl('RUN_LENGTH', [slot('seq')], { includeZero: slot('includeZero') })])),
    baseNodesUsed: ['const', 'operator:!=/if/'],
    controlNodesUsed: ['RUN_LENGTH', 'series_sum', 'series_length'],
    expansionRule: 'Derive indicator through base comparison nodes, segment with RUN_LENGTH(includeZero), then mean=sum(segment_lengths)/count using generic series_sum/series_length.',
  },
  AVAILABILITY: {
    id: 'AVAILABILITY',
    source: '④时间戳可得性',
    mathDefinition: 'I_t = 1(a_t 有效且 a_t <= d_t); P_available = sum I_t / N',
    parameters: { availableAt: '数据可得时点序列 a_t（可为全局或按数据源映射）', decisionTimes: '决策时点序列 d_t', validMask: '可选有效掩码' },
    ast: ctrl('availability', [slot('availableAt'), slot('decisionTimes'), slot('validMask')]),
    baseNodesUsed: ['const'],
    controlNodesUsed: ['availability'],
    expansionRule: 'Structured control availability checks each actually used data source timestamp via subject dates.parseTimestamp: I_t=1(valid and a_t<=d_t); outputs ratio, missing/unparseable/late counts, violation records and passed.',
  },
  OPEN_COUNT: {
    id: 'OPEN_COUNT',
    source: '⑧开仓次数',
    mathDefinition: 'K_open = sum_{t=1..N} 1(w_{t-1} = 0 and w_t != 0), 初始仓位 w_0 = 0',
    parameters: { position: '持仓权重序列 w_t（初始仓位为0）' },
    ast: ctrl('series_sum', [ctrl('STATE_TRANSITION', [slot('position')], { event: 'open' })]),
    baseNodesUsed: ['const'],
    controlNodesUsed: ['STATE_TRANSITION', 'series_sum'],
    expansionRule: 'STATE_TRANSITION(position,event=open) expands 1(w_{t-1}=0 and w_t!=0) with initial previous position 0; series_sum aggregates the event mask.',
  },
  OPEN_FREQUENCY: {
    id: 'OPEN_FREQUENCY',
    source: '⑨平均开仓频率',
    mathDefinition: 'f_open = (A / N) * K_open（次/年），N 为交易周期数，A 为年化系数',
    parameters: { position: '持仓权重序列', A: '年化系数' },
    ast: op('*', op('/', slot('A'), ctrl('series_length', [slot('position')])), ctrl('series_sum', [ctrl('STATE_TRANSITION', [slot('position')], { event: 'open' })])),
    baseNodesUsed: ['operator:*/'],
    controlNodesUsed: ['series_length', 'STATE_TRANSITION', 'series_sum'],
    expansionRule: 'Multiply A/N by K_open using base multiplication/division; K_open expands through STATE_TRANSITION(event=open) and series_sum; N/K_open is a different metric and not mixed.',
  },
  ANNUAL_TURNOVER: {
    id: 'ANNUAL_TURNOVER',
    source: '⑩年化换手率',
    mathDefinition: 'TO_t = |x_t|; TO_annual = (A / N) * sum_{t=1..N} |x_t|',
    parameters: { turnover: '单期换手 x_t（买卖均计入，不除以2；相邻仓位变化与实际成交金额口径必须区分）', A: '年化系数' },
    ast: op('*', op('/', slot('A'), ctrl('series_length', [slot('turnover')])), ctrl('series_sum_abs', [slot('turnover')])),
    baseNodesUsed: ['operator:*/'],
    controlNodesUsed: ['series_length', 'series_sum_abs'],
    expansionRule: 'Expand |x_t| via absolute-value reduction control series_sum_abs (subject neumaier compensated sum), then multiply by A/N using base operators and series_length.',
  },
  EXCESS_RETURN: {
    id: 'EXCESS_RETURN',
    source: '⑪超额收益',
    mathDefinition: 'R_excess = (V_N - 1) - (B_N - 1) = V_N - B_N',
    parameters: { strategyNav: '策略净值序列 V（V_0=1 共享中间变量）', benchmarkNav: '基准净值序列 B（B_0=1 共享中间变量）' },
    ast: op('-',
      op('-', ctrl('series_last', [slot('strategyNav')]), cst(1)),
      op('-', ctrl('series_last', [slot('benchmarkNav')]), cst(1))),
    baseNodesUsed: ['operator:-', 'const:1'],
    controlNodesUsed: ['series_last'],
    expansionRule: 'Take final cumulative NAV V_N/B_N from shared intermediate NAV series (produced once by generic SCAN recurrence) and compute (V_N-1)-(B_N-1); not relative NAV ratio.',
  },
  ANNUAL_RETURN: {
    id: 'ANNUAL_RETURN',
    source: '⑫年化收益',
    mathDefinition: 'R_annual = V_N^(A/N) - 1, V_N = prod_{i=1..N}(1+r_i)',
    parameters: { strategyNav: '策略净值序列 V（V_0=1 共享中间变量，长度 N+1）', A: '年化系数' },
    ast: op('-',
      call('pow', [
        ctrl('series_last', [slot('strategyNav')]),
        op('/', slot('A'), op('-', ctrl('series_length', [slot('strategyNav')]), cst(1))),
      ]),
      cst(1)),
    baseNodesUsed: ['call:pow', 'operator:-//', 'const:1'],
    controlNodesUsed: ['series_last', 'series_length'],
    expansionRule: 'Geometric annualization using shared strategyNav final value V_N and N=len(V)-1, exponent A/N via base division, existing subject pow kernel, subtract 1.',
  },
  MAX_DRAWDOWN: {
    id: 'MAX_DRAWDOWN',
    source: '⑮最大回撤 / 图四 如何自动组合不同制度的树',
    mathDefinition: 'V_0=1, V_t=prod(1+r_i); H_t=max_{0<=i<=t} V_i; DD_t=1 - V_t/H_t; MDD=max_{0<=t<=N} DD_t',
    parameters: { strategyNav: '策略净值序列 V（V_0=1 共享中间变量，由交易制度子树+成本子树生成）' },
    ast: ctrl('series_max', [op('-', cst(1), op('/', slot('strategyNav'), ctrl('cummax', [slot('strategyNav')])))]),
    baseNodesUsed: ['operator:-', 'operator:/', 'const:1'],
    controlNodesUsed: ['cummax', 'series_max'],
    expansionRule: 'Exact tree MAX_t(1 - V_t/CUMMAX(V)_t) with V_0=1 included in peak; strategyNav is the shared NAV subtree computed once by generic SCAN, CUMMAX is structured running-peak control, series_max is structured MAX reduction.',
  },
  WIN_RATIO: {
    id: 'WIN_RATIO',
    source: '⑯胜率',
    mathDefinition: 'HOLDING_PERIOD: WR = sum 1(w_t != 0 and r_t > 0) / sum 1(w_t != 0); ALL_PERIOD: 正收益周期数/全部有效周期数; TRADE_LEVEL: 盈利已完成交易数/已完成交易总数',
    parameters: { position: '持仓权重 w_t', returns: '收益序列 r_t', mode: 'HOLDING_PERIOD | ALL_PERIOD | TRADE_LEVEL', tradeReturns: '逐笔口径所需的已完成交易净收益序列（外部提供时需校验时间区间与成本口径）' },
    ast: winHoldingAst,
    variants: {
      HOLDING_PERIOD: {
        id: 'WIN_RATIO_HOLDING', mathDefinition: 'sum 1(position!=0 and returns>0)/sum 1(position!=0)', parameters: { position: '持仓权重', returns: '收益序列' },
        ast: winHoldingAst, baseNodesUsed: ['operator:>//', 'const:0'], controlNodesUsed: ['FILTER', 'series_sum', 'series_length'],
        expansionRule: 'FILTER(returns, position) extracts held-period returns; numerator=sum(1(heldReturn>0)) via base > and series_sum; denominator=series_length(held); division safe zero-denominator -> NaN. Not a hidden business function.',
      },
      ALL_PERIOD: {
        id: 'WIN_RATIO_ALL', mathDefinition: 'sum 1(returns>0)/N', parameters: { returns: '收益序列' },
        ast: winAllAst, baseNodesUsed: ['operator:>//', 'const:0'], controlNodesUsed: ['series_sum', 'series_length'],
        expansionRule: 'Base > builds positive indicator; series_sum/series_length compute count/N; missing returns propagate NaN.',
      },
      TRADE_LEVEL: {
        id: 'WIN_RATIO_TRADE', mathDefinition: 'sum 1(tradeReturns>0)/count(tradeReturns)', parameters: { tradeReturns: '已完成交易净收益序列' },
        ast: winTradeAst, baseNodesUsed: ['operator:>//', 'const:0'], controlNodesUsed: ['series_sum', 'series_length'],
        expansionRule: 'Base > builds profitable trade indicator; series_sum/series_length compute ratio; missing tradeReturns is configuration error (no silent fallback).',
      },
    },
    baseNodesUsed: ['operator:>//', 'const:0'],
    controlNodesUsed: ['FILTER', 'series_sum', 'series_length'],
    expansionRule: 'Three explicit variant templates selected by confirmed evaluation.winRateMode; HOLDING_PERIOD uses FILTER + base indicator + series_sum/series_length, ALL_PERIOD and TRADE_LEVEL use base indicator + generic reductions.',
  },
};

// Generic slot binding for any definition AST (templates and regime subtrees).
export function bindAstSlots(node, bindings, label = 'ast') {
  if (!node || typeof node !== 'object') return node;
  if (Array.isArray(node)) return node.map(x => bindAstSlots(x, bindings, label));
  if (node.type === 'slot') {
    if (!Object.prototype.hasOwnProperty.call(bindings, node.name)) throw new Error(`${label}: missing binding for slot "${node.name}"`);
    return clone(bindings[node.name]);
  }
  const out = { ...node };
  if (Array.isArray(node.args)) out.args = node.args.map(x => bindAstSlots(x, bindings, label));
  if (node.params) {
    out.params = {};
    for (const [k, v] of Object.entries(node.params)) out.params[k] = bindAstSlots(v, bindings, `${label}.params.${k}`);
  }
  return out;
}

// Bind a template by replacing slot nodes recursively.
export function bindTemplate(templateId, bindings, variantKey = null) {
  const template = METRIC_TEMPLATES[templateId];
  if (!template) throw new Error(`unknown metric template ${templateId}`);
  let selected = template;
  if (variantKey && template.variants) {
    if (!template.variants[variantKey]) throw new Error(`template ${templateId}: unknown variant "${variantKey}"`);
    selected = { ...template, ...template.variants[variantKey] };
  }
  const ast = bindAstSlots(selected.ast, bindings, `template ${templateId}${variantKey ? ':' + variantKey : ''}`);
  return { ...selected, ast, variantId: selected.id, baseTemplateId: template.id };
}
function clone(x) { return JSON.parse(JSON.stringify(x)); }

// ---------- Trading-system definition library ----------
// Each module lists its allowed regimes.  Execution semantics not fixed by the
// formula sheets are marked requiresConfirmation and documented in AMBIGUITIES.
export const TRADING_SYSTEMS = {
  position: {
    title: '仓位制度',
    regimes: {
      LONG_ONLY: {
        id: 'LONG_ONLY', name: '仅多头', mathDefinition: 'w_t = clip(rawTarget_t, 0, 1)（LONG_ONLY 仓位非负且不超过1）',
        inputTypes: { rawTarget: 'series[number]' }, outputTypes: { position: 'series[number] in [0,1]' },
        parameterContract: { min: 0, max: 1, leverage: '可选，默认1；LONG_ONLY 下权重上限为 leverage 且下限为0' },
        timeDependency: 'causal; target event aligned by execution module', applicability: '只做多、不允许卖空',
        boundaryRule: '非有限输入传播为 NaN；连续权重按上下界截断，不归一化',
        astRule: [{ type: 'base-function-subtree', ops: ['min', 'max'], formula: 'max(min(rawTarget, leverage), 0)', params: { leverage: '可选，默认1' } }],
        executableTemplate: call('max', [call('min', [slot('rawTarget'), slot('leverage')]), cst(0)]),
        ambiguityIds: ['U13'], requiresConfirmation: true,
      },
      LONG_SHORT: {
        id: 'LONG_SHORT', name: '多空', mathDefinition: 'w_t = clip(rawTarget_t, -L, L), 默认 L=1',
        inputTypes: { rawTarget: 'series[number]' }, outputTypes: { position: 'series[number] in [-L,L]' },
        parameterContract: { min: -1, max: 1, leverage: '可选，默认1' },
        timeDependency: 'causal', applicability: '允许做空但仓位受杠杆上限约束',
        boundaryRule: '非有限传播；截断到 [-L, L]', astRule: [{ type: 'base-function-subtree', ops: ['min', 'max'], formula: 'max(min(rawTarget, leverage), -leverage)' }],
        executableTemplate: call('max', [call('min', [slot('rawTarget'), slot('leverage')]), op('-', cst(0), slot('leverage'))]),
        ambiguityIds: ['U13'], requiresConfirmation: true,
      },
      CONTINUOUS: {
        id: 'CONTINUOUS', name: '连续仓位', mathDefinition: 'w_t = rawTarget_t（连续权重，不做截断）',
        inputTypes: { rawTarget: 'series[number]' }, outputTypes: { position: 'series[number]' },
        parameterContract: { leverage: '可选，默认不施加额外约束' }, timeDependency: 'causal',
        applicability: '无离散交易区间约束的连续仓位', boundaryRule: '非有限输入传播为 NaN',
        astRule: [{ type: 'identity-subtree', formula: 'rawTarget' }],
        executableTemplate: slot('rawTarget'),
        ambiguityIds: ['U13'], requiresConfirmation: true,
      },
    },
  },
  execution: {
    title: '成交制度',
    regimes: {
      SAME_CLOSE: {
        id: 'SAME_CLOSE', name: '当日收盘成交', mathDefinition: 't日收盘产生目标信号，按收盘价成交；w_t 在 t 期收盘确定，自下一期(close_{t-1}->close_t 口径)起计入收益',
        inputTypes: { signal: 'series[number]', closePrices: 'series[number] optional' }, outputTypes: { position: 'series[number]' },
        parameterContract: { lag: '固定1期对齐（w_t 使用 t-1 期收盘后的目标仓位）' },
        timeDependency: 'causal: output at t uses signal at t-1 only', applicability: '有收盘价即可，无隔夜拆分',
        boundaryRule: '首期无前值，仓位为0；信号缺失传播NaN或按配置 boundary=', 
        astRule: [{ type: 'control', op: 'ASOF_ALIGN', params: { source: 'signal' } }, { type: 'control', op: 'EXECUTION_ALIGN', params: { mode: 'SAME_CLOSE', signalDelay: 1 } }],
        ambiguityIds: ['U02'], requiresConfirmation: true,
      },
      NEXT_CLOSE: {
        id: 'NEXT_CLOSE', name: '次日收盘成交', mathDefinition: 't日收盘信号在 t+1 日收盘成交；w_t 在 t 期使用 t-2 期收盘后的目标仓位',
        inputTypes: { signal: 'series[number]', closePrices: 'series[number] optional' }, outputTypes: { position: 'series[number]' },
        parameterContract: { lag: '固定2期对齐（信号延迟1个交易日执行）' },
        timeDependency: 'causal: output at t uses signal at t-2 only', applicability: '有收盘价即可',
        boundaryRule: '前两期无前值，仓位为0', astRule: [{ type: 'control', op: 'ASOF_ALIGN', params: { source: 'signal' } }, { type: 'control', op: 'EXECUTION_ALIGN', params: { mode: 'NEXT_CLOSE', signalDelay: 2 } }],
        ambiguityIds: ['U02'], requiresConfirmation: true,
      },
      NEXT_OPEN: {
        id: 'NEXT_OPEN', name: '次日开盘成交', mathDefinition: 't日收盘信号在 t+1 日开盘成交；隔夜段(close_t->open_{t+1})用旧仓位，日内段(open_{t+1}->close_{t+1})用新仓位',
        inputTypes: { signal: 'series[number]', openPrices: 'series[number]', closePrices: 'series[number]' }, outputTypes: { position: 'series[number]', periodReturns: 'series[number]' },
        parameterContract: { requireOpenPrices: true },
        timeDependency: 'causal: trade at open t+1 after signal close t', applicability: '必须同时提供 openPrices 与 closePrices',
        boundaryRule: '缺 openPrices 时配置检查报错；首期无隔夜段', astRule: [{ type: 'control', op: 'EXECUTION_ALIGN', params: { mode: 'NEXT_OPEN', splitOvernight: true } }],
        ambiguityIds: ['U02', 'U05'], requiresConfirmation: true,
      },
    },
  },
  rebalance: {
    title: '调仓制度',
    regimes: {
      DAILY: {
        id: 'DAILY', name: '每日调仓', mathDefinition: '每个交易周期更新目标信号：target_t = signal_t',
        inputTypes: { signal: 'series[number]', dates: 'series[date] optional' }, outputTypes: { scheduledSignal: 'series[number]' },
        parameterContract: { frequency: '每期' }, timeDependency: 'causal', applicability: '所有日期',
        boundaryRule: '缺失日期时仍按行顺序逐期调仓', astRule: [{ type: 'control', op: 'REBALANCE_MASK', params: { mode: 'DAILY' } }, { type: 'control', op: 'SCAN', params: { state: 'held', update: 'mask!=0 ? signal_t : held_{t-1}' } }],
        requiresConfirmation: false,
      },
      WEEKLY: {
        id: 'WEEKLY', name: '每周调仓', mathDefinition: '在每个自然周首个交易周期采用该期信号，其余周期沿用周初目标信号',
        inputTypes: { signal: 'series[number]', dates: 'series[ISO date]' }, outputTypes: { scheduledSignal: 'series[number]' },
        parameterContract: { datesRequired: true, weekRule: 'ISO 自然周' }, timeDependency: 'causal',
        applicability: '需要 dates 且为升序 ISO 日期', boundaryRule: '无 dates 时报错；周中缺失沿用上一目标', astRule: [{ type: 'control', op: 'REBALANCE_MASK', params: { mode: 'WEEKLY' } }, { type: 'control', op: 'SCAN', params: { state: 'held', update: 'mask!=0 ? signal_t : held_{t-1}' } }],
        ambiguityIds: ['U03'], requiresConfirmation: true,
      },
      MONTHLY: {
        id: 'MONTHLY', name: '每月调仓', mathDefinition: '在每个自然月首个交易周期采用该期信号，其余周期沿用月初目标信号',
        inputTypes: { signal: 'series[number]', dates: 'series[ISO date]' }, outputTypes: { scheduledSignal: 'series[number]' },
        parameterContract: { datesRequired: true, monthRule: '日历年月(YYYY-MM)' }, timeDependency: 'causal',
        applicability: '需要 dates 且为升序 ISO 日期', boundaryRule: '无 dates 时报错；月中缺失沿用上一目标', astRule: [{ type: 'control', op: 'REBALANCE_MASK', params: { mode: 'MONTHLY' } }, { type: 'control', op: 'SCAN', params: { state: 'held', update: 'mask!=0 ? signal_t : held_{t-1}' } }],
        ambiguityIds: ['U03'], requiresConfirmation: true,
      },
    },
  },
  cost: {
    title: '成本制度',
    regimes: {
      ZERO_COST: {
        id: 'ZERO_COST', name: '零成本', mathDefinition: 'cost_t = 0',
        inputTypes: { tradeNotional: 'series[number]' }, outputTypes: { costRate: 'series[number]' },
        parameterContract: {}, timeDependency: 'causal', applicability: '无交易成本',
        boundaryRule: '始终0', astRule: [{ type: 'control', op: 'SCAN', params: { state: 'cost_rate', update: 'cost_rate_t = 0' } }],
        executableTemplate: cst(0), ambiguityIds: [], requiresConfirmation: false,
      },
      PROPORTIONAL: {
        id: 'PROPORTIONAL', name: '比例成本', mathDefinition: 'cost_t = |deltaWeight_t| * rate（买卖对称）',
        inputTypes: { tradeNotional: 'series[number]', rate: 'scalar' }, outputTypes: { costRate: 'series[number]' },
        parameterContract: { rate: { min: 0, max: 1, required: true } }, timeDependency: 'causal',
        applicability: '买卖均按同一比例计费', boundaryRule: 'rate 缺失或非数值时配置报错；costRate 截断在 [0,1] 外则报错',
        astRule: [{ type: 'control', op: 'SCAN', params: { state: 'cost_rate', update: 'cost_rate_t = abs(w_t - w_{t-1}) * rate', rate: '{regime.cost.rate}' } }],
        executableTemplate: op('*', call('abs', [op('-', sym('cur_position'), sym('prev_position'))]), slot('rate')),
        ambiguityIds: ['U04'], requiresConfirmation: true,
      },
      ASYMMETRIC: {
        id: 'ASYMMETRIC', name: '非对称成本', mathDefinition: 'cost_t = delta>0 ? delta*buyRate : |delta|*sellRate（delta=w_t-w_{t-1}）',
        inputTypes: { tradeNotional: 'series[number]', buyRate: 'scalar', sellRate: 'scalar' }, outputTypes: { costRate: 'series[number]' },
        parameterContract: { buyRate: { min: 0, max: 1, required: true }, sellRate: { min: 0, max: 1, required: true } },
        timeDependency: 'causal', applicability: '买卖费率不同', boundaryRule: '费率缺失报错；按实际仓位增量方向计费',
        astRule: [{ type: 'control', op: 'SCAN', params: { state: 'cost_rate', update: 'delta=w_t-w_{t-1}; cost_rate_t = if(delta>0, delta*buyRate, -delta*sellRate)' } }],
        executableTemplate: op('if', op('>', sym('cur_position'), sym('prev_position')), op('*', op('-', sym('cur_position'), sym('prev_position')), slot('buyRate')), op('*', op('-', sym('prev_position'), sym('cur_position')), slot('sellRate'))),
        ambiguityIds: ['U04'], requiresConfirmation: true,
      },
    },
  },
  cash: {
    title: '现金制度',
    regimes: {
      ZERO_RETURN: {
        id: 'ZERO_RETURN', name: '现金零收益', mathDefinition: 'q_t = 0，组合单期毛收益 = w_t*r_t',
        inputTypes: { position: 'series[number]', assetReturns: 'series[number]' }, outputTypes: { periodReturn: 'series[number]' },
        parameterContract: {}, timeDependency: 'causal', applicability: '现金不计息',
        boundaryRule: '空仓收益为0', astRule: [{ type: 'control', op: 'SCAN', params: { state: 'gross', update: 'w_t*r_t + (1-w_t)*0' } }],
        executableTemplate: cst(0), ambiguityIds: [], requiresConfirmation: false,
      },
      INTEREST_RETURN: {
        id: 'INTEREST_RETURN', name: '现金计息', mathDefinition: 'q_t 为单期现金收益；若给定年化有效率 annualRate，则 q_t = (1+annualRate)^(1/A) - 1；组合毛收益 = w_t*r_t + (1-w_t)*q_t',
        inputTypes: { annualRate: 'scalar optional', cashReturns: 'series[number] optional', A: 'scalar' }, outputTypes: { cashReturn: 'series[number]' },
        parameterContract: { annualRate: '可选标量', cashReturns: '可选序列（优先于 annualRate）', compounding: '默认 annual_effective' },
        timeDependency: 'causal', applicability: '现金部分按配置计息；利率制度与计息频率需确认',
        boundaryRule: 'annualRate 与 cashReturns 均缺失时报错；w_t 为空仓权重的补集按 1-w_t 计', astRule: [{ type: 'control', op: 'SCAN', params: { state: 'gross', update: 'q_t=(1+R)^(1/A)-1; gross_t = w_t*r_t + (1-w_t)*q_t' } }],
        executableTemplate: op('-', call('pow', [op('+', cst(1), slot('annualRate')), op('/', cst(1), slot('A'))]), cst(1)),
        ambiguityIds: ['U05'], requiresConfirmation: true,
      },
    },
  },
  end: {
    title: '期末制度',
    regimes: {
      MARK_TO_MARKET: {
        id: 'MARK_TO_MARKET', name: '期末盯市', mathDefinition: '不强制平仓，最终净值按最后收盘价盯市',
        inputTypes: { position: 'series[number]' }, outputTypes: { finalPosition: 'scalar' },
        parameterContract: {}, timeDependency: 'causal', applicability: '允许持有到期', boundaryRule: '若最后净值无效则指标传播NaN',
        astRule: [{ type: 'control', op: 'END_REGIME', params: { mode: 'MARK_TO_MARKET' } }], ambiguityIds: [], requiresConfirmation: false,
      },
      FORCE_CLOSE: {
        id: 'FORCE_CLOSE', name: '期末强制平仓', mathDefinition: '期末按最后收盘价平掉全部仓位，按卖出/买入方向补计一次性平仓成本，从最终净值扣减',
        inputTypes: { finalPosition: 'scalar', rate: 'scalar optional' }, outputTypes: { finalNav: 'scalar' },
        parameterContract: { feeRate: '可选，默认沿用 cost 费率' }, timeDependency: 'only final period', applicability: '需要最后期价格或最后净值',
        boundaryRule: '最后仓位为0时不产生额外成本；成本后净值<=0标记为无效', astRule: [{ type: 'control', op: 'END_REGIME', params: { mode: 'FORCE_CLOSE' } }], ambiguityIds: ['U06'], requiresConfirmation: true,
      },
    },
  },
};

// ---------- Benchmark definition library ----------
export const BENCHMARKS = {
  BUY_AND_HOLD: {
    id: 'BUY_AND_HOLD', name: '标的买入持有', mathDefinition: 'b_t = P_{t+1}/P_t - 1',
    inputTypes: { price: 'series[number] P_0..P_T' }, outputTypes: { benchmarkReturns: 'series[number] length T' },
    parameterContract: { priceField: '默认 data.price 或 data.closePrices' },
    timeDependency: 'causal; b_t uses P_t and P_{t+1} for t=0..T-1, i.e. period t+1 return; aligned to period index 1..T',
    applicability: '有标的价格序列', boundaryRule: 'P_t=0 时收益为NaN；任一价格非有限则返回NaN；输出长度 T-1（对应期数1..T）',
    astRule: [{ type: 'control', op: 'simple_returns', params: { input: 'price', lag: 1 } }],
    executableTemplate: ctrl('PRICE_RETURNS', [slot('price')]), ambiguityIds: ['U12'], requiresConfirmation: true,
  },
  EXTERNAL_INDEX: {
    id: 'EXTERNAL_INDEX', name: '外部指数', mathDefinition: 'b_t = I_{t+1}/I_t - 1',
    inputTypes: { indexLevel: 'series[number]' }, outputTypes: { benchmarkReturns: 'series[number]' },
    parameterContract: { indexField: '默认 data.benchmarkIndex' }, timeDependency: 'causal',
    applicability: '提供外部基准指数水平序列', boundaryRule: 'I_t=0 时NaN；输出长度 T-1',
    astRule: [{ type: 'control', op: 'simple_returns', params: { input: 'benchmarkIndex', lag: 1 } }],
    executableTemplate: ctrl('PRICE_RETURNS', [slot('benchmarkIndex')]), ambiguityIds: ['U12'], requiresConfirmation: true,
  },
  CASH: {
    id: 'CASH', name: '现金基准', mathDefinition: 'b_t = q_t',
    inputTypes: { cashReturns: 'series[number]' }, outputTypes: { benchmarkReturns: 'series[number]' },
    parameterContract: { cashReturns: '逐期现金收益序列；可由 annualRate/A 按现金制度生成' },
    timeDependency: 'causal per-period', applicability: '提供现金收益或年化无风险利率',
    boundaryRule: '缺失则NaN；如仅给年化率按 (1+Rf)^(1/A)-1 转单期', astRule: [{ type: 'control', op: 'SCAN', params: { state: 'gross', update: 'q_t=(1+R)^(1/A)-1; gross_t = w_t*r_t + (1-w_t)*q_t' } }],
    executableTemplate: op('-', call('pow', [op('+', cst(1), slot('annualRate')), op('/', cst(1), slot('A'))]), cst(1)),
    ambiguityIds: ['U05'], requiresConfirmation: true,
  },
  FIXED_WEIGHT: {
    id: 'FIXED_WEIGHT', name: '每期固定权重组合', mathDefinition: 'b_t = sum_i w_i * r_{i,t}',
    inputTypes: { weights: 'series[number] sum=1', assetReturns: 'matrix[number] [N][K] or [K][N]' }, outputTypes: { benchmarkReturns: 'series[number]' },
    parameterContract: { weights: '每期固定权重，长度=资产数K', assetReturns: '资产收益矩阵' },
    timeDependency: 'causal', applicability: '固定权重多资产组合',
    boundaryRule: '权重长度或资产数不匹配报错；权重和应≈1（容差1e-9）否则兼容性检查失败；资产收益缺失则NaN',
    astRule: [{ type: 'weighted_sum_returns_subtree', builder: 'weighted_sum_columns', args: ['weights', 'assetReturns'] }],
    ambiguityIds: ['U12'], requiresConfirmation: true,
  },
  INITIAL_PORTFOLIO: {
    id: 'INITIAL_PORTFOLIO', name: '初始配置后持有组合', mathDefinition: 'w_{i,0} 为初始权重；W_{i,t}=W_{i,t-1}(1+r_{i,t}) / sum_j W_{j,t-1}(1+r_{j,t}); b_t = sum_i W_{i,t-1} r_{i,t}',
    inputTypes: { initialWeights: 'series[number] sum=1', assetReturns: 'matrix[number]' }, outputTypes: { benchmarkReturns: 'series[number]' },
    parameterContract: { initialWeights: '初始资金配置权重', assetReturns: '各资产逐期收益' },
    timeDependency: 'causal recurrence', applicability: '初始配置后买入并持有，不再平衡权重',
    boundaryRule: '初始权重和应≈1；任一资产净值因子<=0时权重更新报无效；此递推口径需确认',
    astRule: [{ type: 'scan_recurrence_subtree', builder: 'weighted_portfolio_scan', args: ['initialWeights', 'assetReturns'] }],
    ambiguityIds: ['U11', 'U12'], requiresConfirmation: true,
  },
};

// ---------- 16 evaluation metrics (order fixed by definition sheet) ----------
// Same mathematical definition reuses the same templateId; metric-specific
// input bindings and parameters are declared in binding.
const rfBinding = { riskFree: { candidates: ['riskFreeReturns', 'riskFreeRate', 'riskFreeSeries'], default: 'riskFreeReturns' } };
const A = { A: { config: 'evaluation.A' } };

export const METRICS = [
  {
    id: 'signal_sharpe', order: 1, name: '夏普', templateId: 'SHARPE',
    mathDefinition: 'SR = sqrt(A) * Mean(r_t - r_f,t) / Std(r_t - r_f,t)',
    inputTypes: { returns: 'series[number]（信号质量口径可使用独立收益序列 signalReturns）', riskFree: 'scalar or series[number]', A: 'scalar>0' },
    outputTypes: { value: 'scalar' },
    parameterContract: { A: '年化系数，>0', riskFree: '单期无风险收益；若给年化有效率 R_f 则转 (1+R_f)^(1/A)-1', returnsSource: '默认 strategyReturns；若提供 signalReturns 则使用 signalReturns' },
    timeDependency: 'causal; depends on realized returns over evaluation interval',
    applicability: '信号质量筛选可采用独立无成本或不同规则收益序列（图⑤①特别说明）',
    boundaryRule: 'N<2、标准差=0、非有限输入或收益缺失返回 null/NaN；不静默填0',
    binding: {
      returns: { candidates: ['signalReturns', 'strategyReturns'], default: 'strategyReturns', note: '独立信号收益优先' },
      ...rfBinding, ...A,
    },
    astRule: 'SHARPE 模板：sqrt(A) * (sum(e)/N) / sqrt(sum((e-sum(e)/N)^2)/(N-1)), e=returns-riskFree',
    expansionRule: 'Decomposed into base arithmetic, structured series_sum/series_length controls, and existing sqrt kernel; no hidden series_sample_std control.',
    reuseTemplate: 'SHARPE',
  },
  {
    id: 'nonzero_ratio', order: 2, name: '非零占比', templateId: 'NONZERO_RATIO',
    mathDefinition: 'P_signal = (1/N) * sum_{t=1..N} 1(s_t != 0)',
    inputTypes: { x: 'series[number]（默认标准化交易信号 signal，不是原始连续因子）' },
    outputTypes: { value: 'scalar in [0,1]' },
    parameterContract: { input: '默认 signal；可配置为标准化交易信号序列' },
    timeDependency: 'causal', applicability: '衡量标准化交易信号非零比例',
    boundaryRule: 'N=0 返回 null；任一值非有限（缺失）返回 null（严格缺失策略）',
    binding: { x: { candidates: ['signal', 'standardizedSignal'], default: 'signal' } },
    astRule: 'NONZERO_RATIO：series_mean(if(x != 0, 1, 0))',
    expansionRule: 'Base != and if build indicator; structured series_mean control averages across N.',
    reuseTemplate: 'NONZERO_RATIO',
  },
  {
    id: 'signal_mean_duration', order: 3, name: '信号平均持续期', templateId: 'MEAN_RUN_LENGTH',
    mathDefinition: 'D_s = (1/K_s) * sum_j L_j^s（仅有仓位段/非零连续段口径，复用4.2.1）',
    inputTypes: { seq: 'series[number] 指示信号或持仓' },
    outputTypes: { value: 'scalar' },
    parameterContract: { includeZero: 'false（仅非零段，复用仅有仓位段口径）' },
    timeDependency: 'causal segmentation of realized signal path', applicability: '信号/持仓路径分段统计',
    boundaryRule: '无非零段时返回 null（0段平均无定义）；缺失值返回 null',
    binding: { seq: { fromIndicator: { candidates: ['signal', 'standardizedSignal'], default: 'signal' } }, includeZero: { const: false } },
    astRule: 'MEAN_RUN_LENGTH：series_mean(RUN_LENGTH(indicator(signal != 0), includeZero=false))',
    expansionRule: 'Base != builds nonzero indicator; structured RUN_LENGTH segments maximal runs; series_mean averages segment lengths.',
    reuseTemplate: 'MEAN_RUN_LENGTH',
  },
  {
    id: 'time_availability', order: 4, name: '时间戳可得性', templateId: 'AVAILABILITY',
    mathDefinition: 'I_t = 1(a_t 有效且 a_t <= d_t); P_available = sum I_t / N',
    inputTypes: { availableAt: 'series[timestamp] a_t', decisionTimes: 'series[timestamp] d_t', validMask: 'series[bool] optional' },
    outputTypes: { value: 'scalar ratio', missingCount: 'integer', lateCount: 'integer', violations: 'array', passed: 'boolean' },
    parameterContract: { timestamps: 'a_t、d_t 同长度；支持 ISO 日期字符串或 epoch 数值；时区按 ISO 文本原样比较' },
    timeDependency: 'point-in-time check; future data causes passed=false and fails certification',
    applicability: '所有回测准入检查；被使用数据存在未来信息时不得通过认证',
    boundaryRule: 'a_t 缺失/无效计入缺失；无法解析视为无效；a_t > d_t 计入迟到并记录违规；N=0 时比例 null 且 passed=false',
    binding: { availableAt: { symbol: 'availableAt' }, decisionTimes: { symbol: 'decisionTimes' }, validMask: { symbol: 'validMask', optional: true } },
    astRule: 'AVAILABILITY：structured availability control computes I_t, ratio, missing count, late count, violations and pass flag.',
    expansionRule: 'Structured control availability traverses aligned timestamp pairs; no base function extension required.',
    reuseTemplate: 'AVAILABILITY',
  },
  {
    id: 'avg_holding_all', order: 5, name: '平均持仓周期（含空仓段）', templateId: 'MEAN_RUN_LENGTH',
    mathDefinition: 'D_all = (1/K) * sum_{j=1..K} L_j = N/K（全部连续段，含空仓段）',
    inputTypes: { seq: 'series[number] 持仓权重 w_t' }, outputTypes: { value: 'scalar' },
    parameterContract: { includeZero: 'true（包含空仓段）' }, timeDependency: 'causal realized position path',
    applicability: '持仓路径全部连续段平均周期', boundaryRule: 'N=0 或无段返回 null；缺失值返回 null',
    binding: { seq: { fromIndicator: { candidates: ['position'], default: 'position' } }, includeZero: { const: true } },
    astRule: 'MEAN_RUN_LENGTH：series_mean(RUN_LENGTH(indicator(position != 0), includeZero=true))',
    expansionRule: 'Base != builds nonzero indicator; RUN_LENGTH emits both nonzero and zero runs; series_mean averages all run lengths (equals N/K).',
    reuseTemplate: 'MEAN_RUN_LENGTH',
  },
  {
    id: 'avg_holding_hold', order: 6, name: '平均持仓周期（仅有仓位段）', templateId: 'MEAN_RUN_LENGTH',
    mathDefinition: 'D_hold = (1/K_h) * sum_j L_j（仅非零仓位连续段）',
    inputTypes: { seq: 'series[number] 持仓权重 w_t' }, outputTypes: { value: 'scalar' },
    parameterContract: { includeZero: 'false（仅有仓位段）' }, timeDependency: 'causal realized position path',
    applicability: '仅统计非零持仓连续段', boundaryRule: 'K_h=0 返回 null；缺失值返回 null',
    binding: { seq: { fromIndicator: { candidates: ['position'], default: 'position' } }, includeZero: { const: false } },
    astRule: 'MEAN_RUN_LENGTH：series_mean(RUN_LENGTH(indicator(position != 0), includeZero=false))',
    expansionRule: 'Same template and expansion as signal_mean_duration, with position-derived indicator.',
    reuseTemplate: 'MEAN_RUN_LENGTH',
  },
  {
    id: 'holding_ratio', order: 7, name: '持仓占比', templateId: 'NONZERO_RATIO',
    mathDefinition: 'P_hold = (1/N) * sum_{t=1..N} 1(w_t != 0)',
    inputTypes: { x: 'series[number] 持仓权重 w_t' }, outputTypes: { value: 'scalar in [0,1]' },
    parameterContract: { input: '持仓权重 position' }, timeDependency: 'causal',
    applicability: '实际持有资产周期占比', boundaryRule: 'N=0 返回 null；缺失返回 null',
    binding: { x: { candidates: ['position'], default: 'position' } },
    astRule: 'NONZERO_RATIO：series_mean(if(position != 0, 1, 0))',
    expansionRule: 'Reuses NONZERO_RATIO template on position; base != and if plus series_mean control.',
    reuseTemplate: 'NONZERO_RATIO',
  },
  {
    id: 'open_count', order: 8, name: '开仓次数', templateId: 'OPEN_COUNT',
    mathDefinition: 'K_open = sum_{t=1..N} 1(w_{t-1} = 0 and w_t != 0), w_0 = 0',
    inputTypes: { position: 'series[number] w_t' }, outputTypes: { value: 'integer' },
    parameterContract: { initialPosition: '固定0（图⑤⑧：初始仓位为零，首期实际开仓也计一次）' },
    timeDependency: 'causal state transition', applicability: '统计空仓到非空仓的切换次数',
    boundaryRule: 'N=0 返回0；缺失仓位返回 null',
    binding: { position: { candidates: ['position'], default: 'position' } },
    astRule: 'OPEN_COUNT：series_sum(STATE_TRANSITION(position, event=open))',
    expansionRule: 'STATE_TRANSITION identifies opens (prev=0, w_t!=0) with initial previous weight 0; series_sum aggregates the opening events.',
    reuseTemplate: 'OPEN_COUNT',
  },
  {
    id: 'open_frequency', order: 9, name: '平均开仓频率', templateId: 'OPEN_FREQUENCY',
    mathDefinition: 'f_open = (A / N) * K_open（次/年）',
    inputTypes: { position: 'series[number]', A: 'scalar>0' }, outputTypes: { value: 'scalar' },
    parameterContract: { A: '年化系数（每年交易周期数）', notUsed: 'D_open=N/K_open 是另一指标，不得混用' },
    timeDependency: 'causal', applicability: '需要年化系数 A 与开仓次数',
    boundaryRule: 'N=0 返回 null；K_open=0 时 f_open=0（若N>0）；缺失返回 null',
    binding: { position: { candidates: ['position'], default: 'position' }, ...A },
    astRule: 'OPEN_FREQUENCY：A/series_length(position) * series_sum(STATE_TRANSITION(position, event=open))',
    expansionRule: 'Base */ combine A, N and K_open; K_open expands through STATE_TRANSITION and series_sum.',
    reuseTemplate: 'OPEN_FREQUENCY',
  },
  {
    id: 'annual_turnover', order: 10, name: '年化换手率', templateId: 'ANNUAL_TURNOVER',
    mathDefinition: 'TO_t = |x_t|; TO_annual = (A / N) * sum_{t=1..N} |x_t|',
    inputTypes: { turnover: 'series[number] x_t（单期换手权重/成交占净值比）', A: 'scalar>0' }, outputTypes: { value: 'scalar' },
    parameterContract: { A: '年化系数', convention: '买卖均计入换手，不除以2' },
    timeDependency: 'causal', applicability: '基于实际成交金额占成交前净值比例（图⑤⑩）',
    boundaryRule: 'N=0 返回 null；缺失返回 null',
    binding: { turnover: { candidates: ['turnover'], default: 'turnover' }, ...A },
    astRule: 'ANNUAL_TURNOVER：A/series_length(turnover) * series_sum_abs(turnover)',
    expansionRule: 'Structured series_sum_abs computes sum |x_t|; base */ build annualization factor.',
    reuseTemplate: 'ANNUAL_TURNOVER',
  },
  {
    id: 'excess_return', order: 11, name: '超额收益', templateId: 'EXCESS_RETURN',
    mathDefinition: 'R_excess = (V_N - 1) - (B_N - 1) = V_N - B_N',
    inputTypes: { strategyReturns: 'series[number] r_t', benchmarkReturns: 'series[number] b_t' }, outputTypes: { value: 'scalar' },
    parameterContract: { initialNav: 'V_0=B_0=1 固定' }, timeDependency: 'causal over aligned N periods',
    applicability: '累计策略收益减累计基准收益，不是 V_N/B_N - 1',
    boundaryRule: '序列长度不一致报错；N=0 返回 null；非有限输入返回 null',
    binding: { strategyNav: { candidates: ['strategyNav'], default: 'strategyNav' }, benchmarkNav: { candidates: ['benchmarkNav'], default: 'benchmarkNav' } },
    astRule: 'EXCESS_RETURN：(series_last(strategyNav)-1) - (series_last(benchmarkNav)-1)',
    expansionRule: 'Shared NAV intermediates strategyNav/benchmarkNav are produced once by generic SCAN recurrence; base subtraction yields cumulative excess V_N - B_N.',
    reuseTemplate: 'EXCESS_RETURN',
  },
  {
    id: 'annual_return', order: 12, name: '年化收益', templateId: 'ANNUAL_RETURN',
    mathDefinition: 'R_annual = V_N^(A/N) - 1, V_N=prod_{i=1..N}(1+r_i)',
    inputTypes: { returns: 'series[number]', A: 'scalar>0' }, outputTypes: { value: 'scalar' },
    parameterContract: { A: '年化系数', convention: '几何复利年化，不使用单期均值*A近似' },
    timeDependency: 'causal O(N)', applicability: '策略或基准净值累计收益年化',
    boundaryRule: 'N=0 或 V_N<=0 且指数非整数时返回 null；非有限输入 null',
    binding: { strategyNav: { candidates: ['strategyNav'], default: 'strategyNav' }, ...A },
    astRule: 'ANNUAL_RETURN：pow(series_last(strategyNav), A/(series_length(strategyNav)-1)) - 1',
    expansionRule: 'Uses shared strategyNav intermediate produced once by generic SCAN, series_last/series_length controls, existing subject pow kernel and base -1.',
    reuseTemplate: 'ANNUAL_RETURN',
  },
  {
    id: 'sharpe_ratio', order: 13, name: '夏普比率', templateId: 'SHARPE',
    mathDefinition: 'e_t=r_t-r_f,t; SR=sqrt(A)*mean(e)/std(e) with sample std ddof=1',
    inputTypes: { returns: 'series[number]', riskFree: 'scalar or series[number]', A: 'scalar>0' }, outputTypes: { value: 'scalar' },
    parameterContract: { A: '年化系数', riskFree: '固定年化有效率 R_f 时按 r_f,t=(1+R_f)^(1/A)-1 转换', stdDdof: '1（样本标准差）' },
    timeDependency: 'causal', applicability: '策略净值收益风险调整指标',
    boundaryRule: 'N<2 或 std=0 或非有限返回 null；不静默填0',
    binding: { returns: { candidates: ['strategyReturns'], default: 'strategyReturns' }, ...rfBinding, ...A },
    astRule: 'SHARPE：sqrt(A)*(sum(e)/N)/sqrt(sum((e-sum(e)/N)^2)/(N-1)), e=returns-riskFree',
    expansionRule: 'Reuses decomposed SHARPE template, existing subject sqrt kernel, and generic series_sum/series_length controls.',
    reuseTemplate: 'SHARPE',
  },
  {
    id: 'benchmark_sharpe', order: 14, name: '基准夏普比率', templateId: 'SHARPE',
    mathDefinition: 'SR_b = sqrt(A) * Mean(b_t - r_f,t) / Std(b_t - r_f,t)',
    inputTypes: { returns: 'benchmarkReturns b_t', riskFree: 'scalar or series[number]', A: 'scalar>0' }, outputTypes: { value: 'scalar' },
    parameterContract: { A: '与策略夏普使用完全相同的 A、样本区间、无风险利率及样本标准差定义' },
    timeDependency: 'causal', applicability: '复用夏普模板，仅替换收益序列为基准收益',
    boundaryRule: '同 SHARPE：N<2、std=0 或缺失返回 null',
    binding: { returns: { candidates: ['benchmarkReturns'], default: 'benchmarkReturns' }, ...rfBinding, ...A },
    astRule: 'SHARPE：sqrt(A)*(sum(e)/N)/sqrt(sum((e-sum(e)/N)^2)/(N-1)), e=benchmarkReturns-riskFree',
    expansionRule: 'Reuses decomposed SHARPE template with benchmarkReturns binding; same AST template as sharpe_ratio and signal_sharpe.',
    reuseTemplate: 'SHARPE',
  },
  {
    id: 'max_drawdown', order: 15, name: '最大回撤', templateId: 'MAX_DRAWDOWN',
    mathDefinition: 'V_0=1; V_t=prod(1+r_i); H_t=max_{0<=i<=t}V_i; DD_t=1-V_t/H_t; MDD=max_{0<=t<=N}DD_t',
    inputTypes: { returns: 'series[number] r_t' }, outputTypes: { value: 'scalar >= 0' },
    parameterContract: { initialNav: '固定1并纳入初始历史最高净值' },
    timeDependency: 'causal running peak recursion', applicability: '净值回撤统计',
    boundaryRule: 'N=0 或 H_t<=0 或非有限返回 null；输出非负',
    binding: { strategyNav: { candidates: ['strategyNav'], default: 'strategyNav' } },
    astRule: 'MAX_DRAWDOWN：series_max(1 - strategyNav / cummax(strategyNav))',
    expansionRule: 'Upper tree series_max(1 - V/cummax(V)) is invariant; V=strategyNav is the unified NAV intermediate computed once by SCAN from trading/cost subtrees and shared across metrics (not recomputed per metric).',
    reuseTemplate: 'MAX_DRAWDOWN',
  },
  {
    id: 'win_rate', order: 16, name: '胜率', templateId: 'WIN_RATIO',
    mathDefinition: '默认持仓周期胜率 WR = sum 1(w_t != 0 and r_t > 0) / sum 1(w_t != 0)',
    inputTypes: { position: 'series[number] w_t', returns: 'series[number] r_t', tradeReturns: 'series[number] optional' }, outputTypes: { value: 'scalar in [0,1]' },
    parameterContract: { mode: '默认 HOLDING_PERIOD；可选 ALL_PERIOD（正收益周期/全部周期）、TRADE_LEVEL（盈利已完成交易/已完成交易，需 tradeReturns）' },
    timeDependency: 'causal', applicability: '持仓周期胜率为公式表指定口径；其他口径需确认',
    boundaryRule: '持仓周期口径分母=0返回 null；缺失返回 null；逐笔口径缺 tradeReturns 时配置/执行报错',
    binding: { position: { candidates: ['position'], default: 'position' }, returns: { candidates: ['strategyReturns'], default: 'strategyReturns' }, mode: { config: 'evaluation.winRateMode', default: 'HOLDING_PERIOD' }, tradeReturns: { symbol: 'tradeReturns', optional: true } },
    templateVariants: { HOLDING_PERIOD: 'HOLDING_PERIOD', ALL_PERIOD: 'ALL_PERIOD', TRADE_LEVEL: 'TRADE_LEVEL' },
    astRule: 'WIN_RATIO 变体：HOLDING_PERIOD=FILTER(returns,position) 后 sum(>0)/length；ALL_PERIOD=sum(returns>0)/N；TRADE_LEVEL=sum(tradeReturns>0)/N',
    expansionRule: '编译器按确认的 evaluation.winRateMode 选择显式模板变体；均展开为基础比较/筛选及通用 series_sum/series_length，不调用不透明业务函数。',
    reuseTemplate: 'WIN_RATIO',
  },
];


// Attach single-source metadata required for every registered item and link
// each item to the unresolved business-rule IDs it depends on.
const METRIC_AMBIGUITIES = {
  signal_sharpe: ['U01', 'U02', 'U08'], nonzero_ratio: ['U08'],
  signal_mean_duration: ['U02'], time_availability: ['U14'],
  avg_holding_all: ['U02'], avg_holding_hold: ['U02'], holding_ratio: ['U02'],
  open_count: ['U02'], open_frequency: ['U01', 'U02'], annual_turnover: ['U01', 'U04'],
  excess_return: ['U01', 'U02'], annual_return: ['U01'], sharpe_ratio: ['U01', 'U05'],
  benchmark_sharpe: ['U01', 'U05', 'U12'], max_drawdown: ['U01', 'U02'],
  win_rate: ['U07', 'U09'],
};
function enrichCommon(item, source, requiresDefault = true) {
  if (!item.version) item.version = DEFINITION_LIBRARY_VERSION;
  if (!item.definitionSource) item.definitionSource = source;
  if (!item.timeIndexRule) item.timeIndexRule = item.timeDependency;
  if (!item.dataAvailabilityRule) {
    item.dataAvailabilityRule = '使用环节三提供的 availableAt 与决策时点 decisionTimes：仅当 availableAt 有效且 <= decisionTimes 时才可用于决策；ASOF_ALIGN 按可得时点对齐，AVAILABILITY 逐源校验。';
  }
  if (item.requiresConfirmation === undefined) item.requiresConfirmation = requiresDefault;
  if (!item.ambiguityIds) item.ambiguityIds = [];
}
for (const m of METRICS) {
  enrichCommon(m, '回测公式定义表（环节四 16 项指标）', (METRIC_AMBIGUITIES[m.id] || []).length > 0);
  m.ambiguityIds = METRIC_AMBIGUITIES[m.id] || [];
}
for (const [mod, info] of Object.entries(TRADING_SYSTEMS)) {
  for (const r of Object.values(info.regimes)) {
    enrichCommon(r, `交易制度定义库：${mod}/${r.id}`, true);
    if (!r.ambiguityIds) r.ambiguityIds = [];
  }
}
for (const b of Object.values(BENCHMARKS)) {
  enrichCommon(b, `基准定义库：${b.id}`, true);
  if (!b.ambiguityIds) b.ambiguityIds = [];
}
export const METRIC_BY_ID = new Map(METRICS.map(m => [m.id, m]));

// ---------- Missing / unclear definitions requiring Step-1 confirmation ----------
export const AMBIGUITIES = [
  { id: 'U01', topic: '年化系数 A', detail: 'A（每年交易周期数）未在任何指标公式中给定取值来源，要求从环节一参数或 evaluation.A 显式传入，引擎不擅自默认。', defaultChoice: '必须显式提供 evaluation.A（正整数或正实数）' },
  { id: 'U02', topic: '执行制度 SAME_CLOSE/NEXT_OPEN/NEXT_CLOSE 的收益归属与价格口径', detail: '公式表未规定信号与成交价、隔夜/日内收益拆分及费用扣减时点。', defaultChoice: 'SAME_CLOSE: 信号延迟1期、NEXT_CLOSE: 延迟2期、NEXT_OPEN: 隔夜旧仓+日内新仓；成本乘性扣减，可配置确认', requiresConfirmation: true },
  { id: 'U03', topic: '调仓制度的边界（周/月首个交易日）', detail: '周/月调仓的换仓日未明确定义。', defaultChoice: 'ISO自然周/日历月首个数据行调仓，其余沿用', requiresConfirmation: true },
  { id: 'U04', topic: '成本制度计费基数与费率来源', detail: '公式表只规定换手与成本制度枚举，未规定费率、单双边和成本是否计入净值及具体扣减公式。', defaultChoice: 'costRate=|Δw|*rate（或按方向费率），NAV_t = NAV_{t-1}*(1-costRate)*(1+组合毛收益)', requiresConfirmation: true },
  { id: 'U05', topic: '现金计息与无风险利率年化转换', detail: '现金计息频率、单利/复利、年化有效率转换只对夏普给出 r_f,t=(1+R_f)^(1/A)-1；现金制度未明示。', defaultChoice: '现金默认同一年化有效率转换公式 (1+R)^(1/A)-1；提供 cashReturns 时优先', requiresConfirmation: true },
  { id: 'U06', topic: '期末强平 fee 方向与费率', detail: 'FORCE_CLOSE 只说明强制平仓，未给费率与方向。', defaultChoice: '按最后仓位方向用 cost 的卖出/买入费率，乘性扣减最终 NAV', requiresConfirmation: true },
  { id: 'U07', topic: '胜率口径', detail: '图⑤⑯列出三种胜率口径，正文只写出“如果采用持仓周期胜率”的公式；未指定默认口径，也未给逐笔交易收益的完整定义。', defaultChoice: '默认 HOLDING_PERIOD；ALL_PERIOD 同式；TRADE_LEVEL 需外部 tradeReturns 或确认逐笔成本拼接口径', requiresConfirmation: true },
  { id: 'U08', topic: '非零占比/信号的“标准化”定义', detail: '图⑤②说明默认衡量标准化交易信号，但标准化方法（zscore/分位/离散化）未在指标公式中给出，应由上游信号生成确定。', defaultChoice: '直接接收上游标准化后的 signal 序列，不在指标层自行标准化' },
  { id: 'U09', topic: '缺失值在收益/指标归约中的处理', detail: '公式表未规定缺失收益、缺失持仓、缺失时间戳以外字段的处理。', defaultChoice: '除时间戳可得性按缺失计数外，其余指标遇非有限值返回 null/NaN（严格传播），不自动跳过', requiresConfirmation: true },
  { id: 'U10', topic: '零分母/零标准差/常数收益的边界值', detail: '未规定夏普分母为0、胜率分母为0、年化 N=0 时的返回值。', defaultChoice: '统一返回 null/NaN（无效），不静默填0', requiresConfirmation: true },
  { id: 'U11', topic: '初始配置后持有组合(INITIAL_PORTFOLIO)权重递推', detail: '图⑤3.2只写“资金与权重递推”，未给具体递推式。', defaultChoice: 'W_{i,t}=W_{i,t-1}(1+r_{i,t})/Σ_j W_{j,t-1}(1+r_{j,t})，b_t=Σ_i W_{i,t-1}r_{i,t}', requiresConfirmation: true },
  { id: 'U12', topic: '基准/策略收益序列对齐', detail: '买入持有公式 P_{t+1}/P_t-1 给出的是价格区间收益，与策略逐期收益索引需统一。', defaultChoice: '价格序列长 T 输出 T-1 期收益，与 strategyReturns 取公共 N 期对齐；长度不一致由配置校验/对齐策略处理', requiresConfirmation: true },
  { id: 'U13', topic: 'LONG_SHORT/CONTINUOUS 的杠杆与保证金约束', detail: '仓位制度只给名称，无杠杆上限/归一化规则。', defaultChoice: 'LONG_ONLY [0,1]、LONG_SHORT [-1,1]（可配 leverage）、CONTINUOUS 原值不归一化', requiresConfirmation: true },
  { id: 'U14', topic: '时间戳有效性与时区比较', detail: '“a_t有效”未给字段格式、时区和精度。', defaultChoice: '支持 ISO-8601 字符串/epoch 数字；同格式字符串按解析时间比较，无效/缺失计入缺失', requiresConfirmation: true },
];

// Structured control node registry (review specification §5).
export const STRUCTURED_CONTROL_NODES = [
  { id: 'ASOF_ALIGN', purpose: '按可得时点对齐数据', mathDefinition: 'x_aligned[d] = x_i, i = argmax{avail_i <= decision_d}', inputs: ['series', 'availableAt', 'decisionTimes'], outputs: ['alignedSeries'], timeDependency: 'point-in-time only; never uses avail_i > decision_d', boundaryRule: '无可用观测或时间戳无效 -> NaN；缺少时间戳时保持原序列', astRule: 'control ASOF_ALIGN(source, availableAt, decisionTimes)' },
  { id: 'EXECUTION_ALIGN', purpose: '决策时点到成交时点的映射', mathDefinition: 'SAME_CLOSE: w_t=target_{t-1}; NEXT_CLOSE: w_t=target_{t-2}; NEXT_OPEN: 隔夜旧仓 overnightPosition_t=w_{t-1}, 日内新仓 intradayPosition_t=target_{t-1}', inputs: ['target', 'closePrices', 'openPrices', 'assetReturns'], outputs: ['position', 'overnightPosition', 'intradayPosition', 'periodReturns', 'overnightReturns', 'intradayReturns'], timeDependency: 'causal; NEXT_OPEN uses open_t after decision close_{t-1}', boundaryRule: '首期无前值时仓位为0；NEXT_OPEN 缺开盘价报错', astRule: 'control EXECUTION_ALIGN(target, closePrices, openPrices, assetReturns, mode)' },
  { id: 'REBALANCE_MASK', purpose: '确定允许调仓的周期', mathDefinition: 'mask_t = 1 若 t 为日频/自然周首个交易日/自然月首个交易日，否则 0', inputs: ['dates', 'referenceSeries'], outputs: ['maskSeries'], timeDependency: 'causal', boundaryRule: 'WEEKLY/MONTHLY 缺 dates 报错；首行 mask=1', astRule: 'control REBALANCE_MASK(dates, reference, mode)' },
  { id: 'RUN_LENGTH', purpose: '连续信号段和持仓段划分', mathDefinition: '将指示序列划分为极大连续段并返回段长列表 L_1..L_K；includeZero 决定是否包含0段', inputs: ['indicatorSeries'], outputs: ['runLengthList'], timeDependency: 'causal segmentation', boundaryRule: '无非零段返回空列表；缺失值返回 NaN', astRule: 'control RUN_LENGTH(indicator, includeZero)' },
  { id: 'STATE_TRANSITION', purpose: '识别开仓、平仓、反转', mathDefinition: 'open=1(w_{t-1}=0∧w_t!=0), close=1(w_{t-1}!=0∧w_t=0), reverse=1(prev*cur<0); 初始 w_0=0', inputs: ['positionSeries'], outputs: ['eventMask or {open,close,reverse,hold,change}'], timeDependency: 'causal state transition', boundaryRule: '非有限值传播为 NaN；event 未注册报错', astRule: 'control STATE_TRANSITION(position, event?)' },
  { id: 'SCAN', purpose: '跨期资金、持仓、净值递推', mathDefinition: 'S_t = f(S_{t-1}, X_t, θ)，状态可含现金、持仓、净值和订单状态；update 为显式表达式列表', inputs: ['inputSeries...', 'initState', 'updateExpressions'], outputs: ['stateSeriesMap'], timeDependency: 'causal recurrence; S_t only depends on S_{t-1}, X_t', boundaryRule: '初值由 initState 显式给出；缺失输入按表达式传播 NaN', astRule: 'control SCAN(inputs, initState, update: {state_t = expr(prev_*, cur_*, x_*)} , outputs)' },
  { id: 'TRADE_GROUP', purpose: '将成交记录划分为完整交易', mathDefinition: '将连续同方向非零持仓段合并为完整交易 {groupId,start,end,entryIndex,exitIndex,direction,bars}', inputs: ['positionSeries'], outputs: ['tradeGroups[]'], timeDependency: 'causal position path grouping', boundaryRule: '零仓或方向反转切分新交易；无持仓返回空列表', astRule: 'control TRADE_GROUP(position)' },
  { id: 'FILTER', purpose: '根据条件筛选数据', mathDefinition: 'filter(values, condition) = [values_t for t where condition_t 有效且 != 0]', inputs: ['values', 'condition'], outputs: ['filteredValues'], timeDependency: 'causal', boundaryRule: '长度不一致报错；缺失条件视为不选中', astRule: 'control FILTER(values, condition)' },
];

for (const a of AMBIGUITIES) {
  if (!a.sourceConflict) a.sourceConflict = a.detail;
  if (!a.options) a.options = [a.defaultChoice];
  if (!a.impact) a.impact = '影响回测结果口径与正式生产可用性；未确认前输出 productionReady=false 与 confirmationRequired 清单';
  if (!a.affectedFilesAndMetrics) a.affectedFilesAndMetrics = 'oplib/src/backtest/definitions.mjs; oplib/src/backtest/compiler.mjs; 相关制度/指标';
  if (a.requiresConfirmation === undefined) a.requiresConfirmation = true;
}

// Serializable definition dump used by generator/docs/tests.
export function dumpDefinitions() {
  return {
    version: DEFINITION_LIBRARY_VERSION,
    definitionLibraryVersion: DEFINITION_LIBRARY_VERSION,
    astSchemaVersion: AST_SCHEMA_VERSION,
    requiredFields: REQUIRED_REGISTRATION_FIELDS,
    templates: METRIC_TEMPLATES,
    structuredControlNodes: STRUCTURED_CONTROL_NODES,
    tradingSystems: TRADING_SYSTEMS,
    benchmarks: BENCHMARKS,
    metrics: METRICS,
    ambiguities: AMBIGUITIES,
  };
}
