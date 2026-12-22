import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { getCatalog, getAuxiliaryCatalog } from '../src/index.mjs';

const operators = getCatalog();
const entries = new Map(operators.map(op => [op.name, op]));
const repo = new URL('../../', import.meta.url);
const handbook = new URL('docs/03_算子手册.md', repo);
const catalog = new URL('docs/catalog.json', repo);
const checkOnly = process.argv.includes('--check');
const groups = ['base','time_series','cross_section','distribution','scale','combine','technical'];
const titles = ['基础数学（逐元素、比较和条件）','时序算子','横截面算子','分布与变换','尺度、缩尾和 PCA','组合算子','经典技术指标'];
const escape = x => String(x || '').replaceAll('|', '\\|').replaceAll('\n', ' ');
const positions = list => list.length ? list.map(i => i + 1).join(',') : '—';
const range = op => op.minArgs === op.maxArgs ? op.minArgs : `${op.minArgs}–${op.maxArgs}`;
function section(category, n) {
  const group = operators.filter(op => op.category === category);
  const lines = [
    `## ${n + 2}. ${titles[n]}（${group.length} 个）`, '',
    '| 算子 | 参数个数 | 窗口位置 | 滞后位置 | 数学定义 | 边界与说明 |',
    '|---|---|---|---|---|---|',
  ];
  for (const op of group) {
    lines.push(`| \`${op.name}\` | ${range(op)} | ${positions(op.windowArgs)} | ${positions(op.lagArgs)} | ${escape(op.formula)} | ${escape(op.edge || op.semantics)} |`);
  }
  return lines.join('\n');
}
const markdown = readFileSync(handbook, 'utf8');
const start = markdown.indexOf('## 2.');
const end = markdown.indexOf('## 9.', start);
assert.ok(start > 0 && end > start && entries.size === 235);
const generated = markdown.slice(0, start) + groups.map(section).join('\n\n') + '\n\n' + markdown.slice(end);
const json = JSON.stringify({ version: '1.0.0', mathjs: '15.3.0', count: entries.size, operators, auxiliary: getAuxiliaryCatalog() }, null, 1) + '\n';
if (checkOnly) {
  assert.equal(markdown, generated, 'handbook differs from registry');
  assert.ok(readFileSync(catalog, 'utf8') === json, 'catalog differs from registry');
} else {
  writeFileSync(handbook, generated);
  writeFileSync(catalog, json);
}
