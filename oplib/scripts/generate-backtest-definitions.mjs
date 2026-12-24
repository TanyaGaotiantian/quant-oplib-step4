#!/usr/bin/env node
// Generate machine-readable backtest definitions and the operator handbook from
// the single definition library in src/backtest/definitions.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { dumpDefinitions, REQUIRED_REGISTRATION_FIELDS, DEFINITION_LIBRARY_VERSION, AST_SCHEMA_VERSION } from '../src/backtest/definitions.mjs';
import { BACKTEST_SCHEMA_VERSION, BACKTEST_CONFIG_SCHEMA } from '../src/backtest/schema.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..', '..');
const docs = path.join(root, 'docs');
fs.mkdirSync(docs, { recursive: true });

const defs = dumpDefinitions();
const checkOnly = process.argv.includes('--check');

function validateItem(kind, item) {
  for (const f of REQUIRED_REGISTRATION_FIELDS) {
    if (item[f] === undefined || item[f] === null || item[f] === '') {
      throw new Error(`${kind} ${item.id ?? item.type ?? '?'} missing required field ${f}`);
    }
  }
}
for (const m of defs.metrics) validateItem('metric', m);
for (const [mod, info] of Object.entries(defs.tradingSystems)) {
  for (const r of Object.values(info.regimes)) validateItem(`trading.${mod}`, r);
}
for (const b of Object.values(defs.benchmarks)) validateItem('benchmark', b);

const jsonPath = path.join(docs, 'backtest_definitions.json');
const jsonText = JSON.stringify(defs, null, 2) + '\n';
if (!checkOnly) fs.writeFileSync(jsonPath, jsonText);

const esc = (x) => String(x).replace(/\|/g, '\\|').replace(/\n/g, ' ');
const lines = [];
lines.push(`# 统一回测模块定义手册（quant-oplib-step4 J分支集成版 v${DEFINITION_LIBRARY_VERSION}）`);
lines.push('');
lines.push('> 本文档由 `oplib/scripts/generate-backtest-definitions.mjs` 从 `oplib/src/backtest/definitions.mjs` 与 `schema.mjs` 自动生成，与生产执行引擎保持同源。禁止手工单独维护。');
lines.push(`> 定义库版本 ${DEFINITION_LIBRARY_VERSION}；AST Schema 版本 ${AST_SCHEMA_VERSION}；配置 Schema 版本 ${BACKTEST_SCHEMA_VERSION}。`);
lines.push('');
lines.push('## 0. 范围与约定');
lines.push('');
lines.push('- 全量 16 项评价指标全部注册，相同数学定义复用同一 AST 模板（SHARPE / NONZERO_RATIO / MEAN_RUN_LENGTH）。');
lines.push('- 交易制度定义库覆盖仓位、成交、调仓、成本、现金、期末 6 个模块。');
lines.push('- 基准定义库覆盖买入持有、外部指数、现金、每期固定权重组合、初始配置后持有组合。');
lines.push('- 生产执行路径：环节一标准 JSON → `validateBacktestConfig` → `compileBacktestConfig` → `executeBacktest`；生产指标值只从编译后的 AST 计算，不在引擎中另写一套指标公式。');
lines.push('- 基础算子/数值稳定内核复用主体项目 J 分支 quant-oplib 注册算子（`resolveOperator`/`OPS` 的 `sqrt`、`pow`、`abs`、`min`、`max` 等）与主体 `dates.parseTimestamp`/`stats` 内核，回测只增加结构化控制节点。');
lines.push('- 缺失/不明确口径集中在第 5 节，需与环节一口径逐项确认；默认行为均在定义中显式记录。');
lines.push('');
lines.push('## 1. 结构化字段');
lines.push('');
lines.push('每个注册项均包含：' + REQUIRED_REGISTRATION_FIELDS.map(x => '`' + x + '`').join('、') + '。');
lines.push('');
lines.push('## 1.1 固定字段映射与配置 Schema');
lines.push('');
lines.push('字段别名由 `oplib/src/backtest/schema.mjs` 固定表解析，模型不得临时判断字段含义：');
lines.push('');
lines.push('```json');
lines.push(JSON.stringify(BACKTEST_CONFIG_SCHEMA.fixedFieldAliases, null, 2));
lines.push('```');
lines.push('');
lines.push('缺失业务配置时返回 `E_BAD_CONFIG` 且 `detail.missingFields` 列出缺失字段清单，不自行推测制度。');
lines.push('');
lines.push('## 1.2 结构化控制节点（回测层新增，不扩充基础函数）');
lines.push('');
lines.push('| 节点 | 用途 | 数学定义 | 输入 | 输出 | 时间依赖 | 边界处理 | AST 规则 |');
lines.push('|---|---|---|---|---|---|---|---|');
for (const n of defs.structuredControlNodes) {
  lines.push(`| ${n.id} | ${esc(n.purpose)} | ${esc(n.mathDefinition)} | ${esc(JSON.stringify(n.inputs))} | ${esc(JSON.stringify(n.outputs))} | ${esc(n.timeDependency)} | ${esc(n.boundaryRule)} | ${esc(n.astRule)} |`);
}
lines.push('');
lines.push('每种交易制度不是独立回测程序或不可审计的黑箱函数，而是可插拔的 AST 子树/结构化节点；`SCAN` 统一表达 S_t = f(S_{t-1}, X_t, θ)，状态可包含现金、持仓、净值和订单状态。');
lines.push('交易制度子树负责生成策略收益 r，成交成本子树挂在策略收益节点下；最大回撤等上层公式树保持不变，仅其下方的 NAV/CUMPROD 子树随制度组合变化，重复子树（如 V=CUMPROD(1+r)）由安全 CSE 合并为共享节点。');
lines.push('');
lines.push('## 2. 16 项评价指标注册表');
lines.push('');
lines.push('| 序号 | 指标 | 模板 | 数学定义 | 输入类型 | 输出类型 | 参数合约 | 时间依赖/索引 | 可得时点规则 | 适用条件 | 边界处理 | AST 展开规则 | 来源/版本 | 需确认/关联口径 |');
lines.push('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|');
for (const m of defs.metrics) {
  lines.push(`| ${m.order} | ${esc(m.name)} (\`${m.id}\`) | ${m.templateId} | ${esc(m.mathDefinition)} | ${esc(JSON.stringify(m.inputTypes))} | ${esc(JSON.stringify(m.outputTypes))} | ${esc(JSON.stringify(m.parameterContract))} | ${esc(m.timeIndexRule)} | ${esc(m.dataAvailabilityRule)} | ${esc(m.applicability)} | ${esc(m.boundaryRule)} | ${esc(m.astRule)} | ${esc(m.definitionSource)} v${m.version} | ${m.requiresConfirmation?'是':'否'} / ${esc((m.ambiguityIds||[]).join(','))} |`);
}
lines.push('');
lines.push('### 2.1 可复用 AST 模板');
lines.push('');
for (const t of Object.values(defs.templates)) {
  lines.push(`#### ${t.id}`);
  lines.push('');
  lines.push(`- 来源：${t.source}`);
  lines.push(`- 数学定义：${t.mathDefinition}`);
  lines.push(`- 参数：${esc(JSON.stringify(t.parameters))}`);
  lines.push(`- 基础节点：${t.baseNodesUsed.join(', ')}`);
  lines.push(`- 结构化控制节点：${t.controlNodesUsed.join(', ')}`);
  lines.push(`- 展开规则：${t.expansionRule}`);
  lines.push('');
  lines.push('```json');
  lines.push(JSON.stringify(t.ast, null, 2));
  lines.push('```');
  lines.push('');
  if (t.variants) {
    for (const [vk, v] of Object.entries(t.variants)) {
      lines.push(`**变体 ${vk}（${v.id}）**：${esc(v.mathDefinition)}；控制节点 ${v.controlNodesUsed.join(', ')}`);
      lines.push('');
      lines.push('```json');
      lines.push(JSON.stringify(v.ast, null, 2));
      lines.push('```');
      lines.push('');
    }
  }
}
lines.push('## 3. 交易制度定义库');
lines.push('');
for (const [mod, info] of Object.entries(defs.tradingSystems)) {
  lines.push(`### 3.${Object.keys(defs.tradingSystems).indexOf(mod) + 1} ${info.title}（${mod}）`);
  lines.push('');
  lines.push('| 制度 | 数学定义 | 输入类型 | 输出类型 | 参数合约 | 时间依赖/索引 | 可得时点规则 | 适用条件 | 边界处理 | 可执行 AST 展开规则 | 可执行模板 | 需确认/关联口径 |');
  lines.push('|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of Object.values(info.regimes)) {
    lines.push(`| ${r.name} (\`${r.id}\`) | ${esc(r.mathDefinition)} | ${esc(JSON.stringify(r.inputTypes))} | ${esc(JSON.stringify(r.outputTypes))} | ${esc(JSON.stringify(r.parameterContract))} | ${esc(r.timeIndexRule)} | ${esc(r.dataAvailabilityRule)} | ${esc(r.applicability)} | ${esc(r.boundaryRule)} | ${esc(JSON.stringify(r.astRule))} | ${r.executableTemplate?esc(JSON.stringify(r.executableTemplate)):'—'} | ${r.requiresConfirmation?'是':'否'} / ${esc((r.ambiguityIds||[]).join(','))} |`);
  }
  lines.push('');
}
lines.push('## 4. 基准定义库');
lines.push('');
lines.push('| 基准 | 数学定义 | 输入类型 | 输出类型 | 参数合约 | 时间依赖/索引 | 可得时点规则 | 适用条件 | 边界处理 | 可执行 AST 展开规则 | 可执行模板 | 需确认/关联口径 |');
lines.push('|---|---|---|---|---|---|---|---|---|---|---|---|');
for (const b of Object.values(defs.benchmarks)) {
  lines.push(`| ${b.name} (\`${b.id}\`) | ${esc(b.mathDefinition)} | ${esc(JSON.stringify(b.inputTypes))} | ${esc(JSON.stringify(b.outputTypes))} | ${esc(JSON.stringify(b.parameterContract))} | ${esc(b.timeIndexRule)} | ${esc(b.dataAvailabilityRule)} | ${esc(b.applicability)} | ${esc(b.boundaryRule)} | ${esc(JSON.stringify(b.astRule))} | ${b.executableTemplate?esc(JSON.stringify(b.executableTemplate)):'—（动态K构建，见 astRule.builder）'} | ${b.requiresConfirmation?'是':'否'} / ${esc((b.ambiguityIds||[]).join(','))} |`);
}
lines.push('');
lines.push('## 5. 缺失或不明确定义（待集中确认）');
lines.push('');
lines.push('| ID | 未确定事项 | 来源冲突或缺失 | 可选口径 | 结果影响 | 涉及文件及指标 | 当前兼容默认值 | 是否需确认 |');
lines.push('|---|---|---|---|---|---|---|---|');
for (const a of defs.ambiguities) {
  lines.push(`| ${a.id} | ${esc(a.topic)} | ${esc(a.sourceConflict)} | ${esc((a.options||[]).join('；'))} | ${esc(a.impact)} | ${esc(a.affectedFilesAndMetrics)} | ${esc(a.defaultChoice)} | ${a.requiresConfirmation ? '是' : '否'} |`);
}
lines.push('');
const mdPath = path.join(docs, '12_回测模块算子手册.md');
const mdText = lines.join('\n') + '\n';
if (checkOnly) {
  const existingJson = fs.existsSync(jsonPath) ? fs.readFileSync(jsonPath, 'utf8') : '';
  const existingMd = fs.existsSync(mdPath) ? fs.readFileSync(mdPath, 'utf8') : '';
  if (existingJson !== jsonText) throw new Error('docs/backtest_definitions.json differs from definitions library');
  if (existingMd !== mdText) throw new Error('docs/12_回测模块算子手册.md differs from definitions library');
  console.log(JSON.stringify({ ok: true, check: 'PASS', metrics: defs.metrics.length, benchmarks: Object.keys(defs.benchmarks).length, tradingModules: Object.keys(defs.tradingSystems).length, ambiguities: defs.ambiguities.length }));
} else {
  fs.writeFileSync(mdPath, mdText);
  console.log(JSON.stringify({ ok: true, json: jsonPath, handbook: mdPath, metrics: defs.metrics.length, benchmarks: Object.keys(defs.benchmarks).length, tradingModules: Object.keys(defs.tradingSystems).length, ambiguities: defs.ambiguities.length }));
}
