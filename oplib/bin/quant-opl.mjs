#!/usr/bin/env node
import fs from 'node:fs';
import process from 'node:process';
import { getCatalog, OP_NAMES, OPS, compileFormula, evaluateBatch, validateFormula, evaluateFormula } from '../src/index.mjs';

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

try {
  if (cmd === 'catalog') {
    out({ version: '1.0.0', mathjs: '15.3.0', count: OPS.size, operators: getCatalog() });
  } else if (cmd === 'version') {
    out({ version: '1.0.0', operatorCount: OPS.size });
  } else if (cmd === 'validate') {
    const expr = args.formula || args._[1];
    const symbols = (args.symbols || '').split(',').map(s => s.trim()).filter(Boolean);
    const allowedWindows = args.windows ? args.windows.split(',').map(Number) : undefined;
    const res = validateFormula(expr, { symbols, allowedWindows });
    out(res);
  } else if (cmd === 'eval') {
    const payloadText = args.input ? fs.readFileSync(args.input, 'utf8') : readStdin();
    const payload = JSON.parse(payloadText);
    const data = payload.columns || payload.data || {};
    const dates = payload.dates || null;
    const symbols = payload.options?.symbols || Object.keys(data);
    const options = { symbols, dates, allowedWindows: payload.options?.allowedWindows, T: payload.options?.T };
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
  } else if (cmd === 'help') {
    process.stdout.write(`quant-opl - financial operator library on mathjs\nCommands:\n  catalog [--pretty]\n  validate --formula EXPR --symbols a,b [--windows 5,10,...]\n  eval --input payload.json [--output result.json]\n  version\n`);
  } else {
    throw new Error(`unknown command: ${cmd}`);
  }
} catch (e) {
  out({ ok: false, error: { code: e.code || 'E_CLI', message: e.message, detail: e.detail || null } });
  process.exit(1);
}
