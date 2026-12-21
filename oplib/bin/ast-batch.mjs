#!/usr/bin/env node
// Read JSONL {id, expr} on stdin; write JSONL {id, ast_json, functions, symbols, nodes} on stdout.
import readline from 'node:readline';
import { compileFormula } from '../src/ast.mjs';
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  let rec;
  try {
    const req = JSON.parse(line);
    const syms = req.symbols || [...new Set(req.expr.match(/[A-Za-z_][A-Za-z0-9_]*/g) || [])];
    const compiled = compileFormula(req.expr, { symbols: syms, allowedWindows: req.allowedWindows });
    process.stdout.write(JSON.stringify({ id: req.id, ast_json: JSON.stringify(compiled.astJson), functions: compiled.functions, symbols: compiled.symbols, nodes: compiled.nodes }) + '\n');
  } catch (e) {
    const id = (() => { try { return JSON.parse(line).id; } catch { return null; } })();
    process.stdout.write(JSON.stringify({ id, error: e.message, code: e.code || 'E_AST' }) + '\n');
  }
});
