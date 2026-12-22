#!/usr/bin/env node
// Read JSONL {id, expr, symbols?}; emit generator trees or use --dsl for raw mathjs ASTs.
import readline from 'node:readline';
import { compileFormula, generateFormulaTree } from '../src/index.mjs';

const rawAst = process.argv.includes('--dsl', 2);
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  let id;
  try {
    const req = JSON.parse(line);
    id = req.id;
    let result;
    if (rawAst) {
      const symbols = req.symbols ?? req.expr?.match?.(/[A-Za-z_][A-Za-z0-9_]*/g) ?? [];
      result = compileFormula(req.expr, { symbols, allowedWindows: req.allowedWindows });
    } else {
      result = generateFormulaTree(req.expr, { symbols: req.symbols, allowedWindows: req.allowedWindows, allowPartial: req.allowPartial });
    }
    const { tree, astJson, functions, symbols, nodes, complete, unresolved } = result;
    process.stdout.write(JSON.stringify({ id, ast_json: JSON.stringify(tree ?? astJson), functions, symbols, nodes, complete, unresolved }) + '\n');
  } catch (e) {
    process.stdout.write(JSON.stringify({ id: id ?? null, error: e.message, code: e.code || 'E_AST' }) + '\n');
  }
});
