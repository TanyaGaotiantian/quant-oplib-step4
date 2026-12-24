#!/usr/bin/env node
import fs from 'node:fs';
import process from 'node:process';
import { getCatalog, getAuxiliaryCatalog, OPS, evaluateBatch, validateFormula, evaluateFormula, generateFormulaTree, stableRewriteRules } from '../src/index.mjs';
import { runBacktest, validateBacktestConfig, compileBacktestConfig, executeBacktest } from '../src/backtest/index.mjs';
import { spawnSync } from 'node:child_process';
import { delimiter } from 'node:path';
import { fileURLToPath } from 'node:url';

function readStdin() {
  return fs.readFileSync(0, 'utf8');
}
function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith('--')) { args[k] = next; i++; } else args[k] = true;
    } else args._.push(a);
  }
  return args;
}
const args = parseArgs(process.argv.slice(2));
const cmd = args._[0] || 'help';

function out(obj) { process.stdout.write(JSON.stringify(obj, null, args.pretty ? 2 : 0) + '\n'); }

function formatTree(node, prefix = '', connector = '') {
  const label = node.op ?? node.name ?? (node.type === 'sample' ? `sample[${node.index}] @ ${node.at}` : node.value ?? node.type);
  const lines = [prefix + connector + label];
  const childPrefix = prefix + (connector === '├─ ' ? '│  ' : connector ? '   ' : '');
  for (const [i, child] of (node.args ?? []).entries()) {
    lines.push(formatTree(child, childPrefix, i === node.args.length - 1 ? '└─ ' : '├─ '));
  }
  return lines.join('\n');
}

try {
  if (cmd === 'catalog') {
    out({ version: '1.0.0', mathjs: '15.3.0', count: OPS.size, operators: getCatalog(), auxiliary: getAuxiliaryCatalog() });
  } else if (cmd === 'rewrite-rules') {
    out(stableRewriteRules);
  } else if (cmd === 'version') {
    out({ version: '1.0.0', operatorCount: OPS.size });
  } else if (cmd === 'validate') {
    const expr = args.formula || args._[1];
    const symbols = (args.symbols || '').split(',').map(s => s.trim()).filter(Boolean);
    const allowedWindows = args.windows ? args.windows.split(',').map(Number) : undefined;
    const res = validateFormula(expr, { symbols, allowedWindows });
    out(res);
  } else if (cmd === 'tree') {
    const expr = args.formula || args._[1];
    if (args.symbols === true) throw new Error('--symbols requires a comma-separated list');
    const symbols = args.symbols?.split(',').map(s => s.trim()).filter(Boolean);
    const result = generateFormulaTree(expr, { symbols, allowPartial: !!args['allow-partial'], rewriteStable: !args['no-stable-rewrite'] });
    if (args.text) process.stdout.write(formatTree(result.tree) + '\n');
    else out(result);
  } else if (cmd === 'excel') {
    const input = args.input ? fs.readFileSync(args.input, 'utf8') : await new Promise((resolve,reject) => {
      let value = '';
      process.stdin.setEncoding('utf8');
      process.stdin.on('data',chunk => { value += chunk; });
      process.stdin.on('end',() => resolve(value));
      process.stdin.on('error',reject);
    });
    const preferred = fileURLToPath(new URL('../../.venv/bin/python', import.meta.url));
    const python = process.env.QUANT_OPLIB_PYTHON || (fs.existsSync(preferred) ? preferred : 'python3');
    const result = spawnSync(python, ['-m','quant_oplib.excel_cli'], {
      input, encoding:'utf8', maxBuffer:64*1024*1024,
      env:{...process.env, QUANT_OPLIB_NODE:process.execPath,
        PYTHONPATH:[fileURLToPath(new URL('../python/',import.meta.url)),process.env.PYTHONPATH].filter(Boolean).join(delimiter)},
    });
    if (result.error) throw result.error;
    out(JSON.parse(result.stdout));
    process.exitCode = result.status ?? 1;
  } else if (cmd === 'eval') {
    const payloadText = args.input ? fs.readFileSync(args.input, 'utf8') : readStdin();
    const payload = JSON.parse(payloadText);
    const data = payload.columns || payload.data || {};
    const dates = payload.dates || null;
    const symbols = payload.options?.symbols || Object.keys(data);
    const options = { ...payload.options, symbols, dates };
    for (const key of ['available_at','decision_at','computed_at','purpose']) {
      if (Object.hasOwn(payload,key)) options[key] = payload[key];
    }
    if (payload.formulas && Array.isArray(payload.formulas)) {
      const results = evaluateBatch(payload.formulas, data, options);
      if (payload.options?.includeValues === false) {
        for (const r of results) delete r.values;
      }
      const output = { results, meta: { count: results.length, ok: results.filter(r => r.ok).length, failed: results.filter(r => !r.ok).length } };
      if (args.output) fs.writeFileSync(args.output, JSON.stringify(output)); else out(output);
    } else if (payload.formula) {
      const res = evaluateFormula(payload.formula, data, options);
      if (args.output) fs.writeFileSync(args.output, JSON.stringify(res)); else out(res);
    } else {
      throw new Error('eval payload requires formula or formulas');
    }
  } else if (cmd === 'backtest') {
    const payloadText = args.input ? fs.readFileSync(args.input, 'utf8') : readStdin();
    const payload = JSON.parse(payloadText);
    const config = payload.config ?? payload;
    const data = payload.data ?? payload.columns ?? payload.dataset ?? config.data ?? null;
    const options = payload.options || {};
    let result;
    if (args.validate) result = validateBacktestConfig(config, { data });
    else if (args.compile) result = compileBacktestConfig(config, { ...options, data });
    else result = runBacktest(config, data, options);
    if (args.output) fs.writeFileSync(args.output, JSON.stringify(result)); else out(result);
  } else if (cmd === 'help') {
    process.stdout.write(`quant-opl - financial operator library on mathjs\nCommands:\n  catalog [--pretty]\n  rewrite-rules [--pretty]\n  validate --formula EXPR --symbols a,b [--windows 5,10,...]\n  tree --formula EXPR [--symbols a,b] [--allow-partial] [--no-stable-rewrite] [--pretty | --text]\n  eval --input payload.json [--output result.json]\n  excel --input payload.json\n  backtest --input payload.json [--output result.json] [--validate | --compile]\n  version\n`);
  } else {
    throw new Error(`unknown command: ${cmd}`);
  }
} catch (e) {
  out({ ok: false, error: { code: e.code || 'E_CLI', message: e.message, detail: e.detail || null } });
  process.exit(1);
}
