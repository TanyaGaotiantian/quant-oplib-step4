#!/usr/bin/env node
// Persistent JSON-lines worker: avoids mathjs startup cost per evaluation call.
import readline from 'node:readline';
import process from 'node:process';
import { evaluateBatch } from '../src/index.mjs';
import { certificationCandidates } from '../src/certification-plan.mjs';

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
    const columns = req.columns || req.data || {};
    const dates = req.dates || null;
    const options = {
      ...req.options,
      symbols: req.symbols || Object.keys(columns),
      dates,
      allowedWindows: req.allowedWindows || req.options?.allowedWindows,
      T: req.T,
    };
    const results = req.action === 'certification_candidates'
      ? certificationCandidates(req.formulas, columns, { ...options, maxTraceCells: req.maxTraceCells, cells: req.cells })
      : evaluateBatch(req.formulas || [], columns, options);
    if (req.includeValues === false) {
      for (const r of results) delete r.values;
    }
    process.stdout.write(JSON.stringify({ ok: true, results }) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({ ok: false, error: { code: e.code || 'E_WORKER', message: e.message, detail: e.detail || null } }) + '\n');
  }
});
