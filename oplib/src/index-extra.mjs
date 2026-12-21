import { compileFormula } from './ast.mjs';
import { OPS } from './ops/registry.mjs';
import { OplibError } from './errors.mjs';

export function validateFormula(expr, options = {}) {
  const compiled = compileFormula(expr, options);
  return {
    ok: true, expr, symbols: compiled.symbols, functions: compiled.functions, nodes: compiled.nodes,
    astJson: compiled.astJson,
  };
}
export function evaluateFormula(expr, data, options = {}) {
  const symbols = options.symbols || Object.keys(data || {});
  const compiled = compileFormula(expr, { ...options, symbols });
  const res = compiled.evaluate(data, { dates: options.dates, T: options.T });
  return { ...res, certified: false, symbols: compiled.symbols, functions: compiled.functions, nodes: compiled.nodes, astJson: compiled.astJson };
}
export function evaluateBatch(formulas, data, options = {}) {
  const symbols = options.symbols || Object.keys(data || {});
  const dates = options.dates || null;
  const results = [];
  for (const f of formulas) {
    const id = typeof f === 'string' ? f : f.id;
    const expr = typeof f === 'string' ? f : f.expr;
    try {
      const compiled = compileFormula(expr, { ...options, symbols });
      const res = compiled.evaluate(data, { dates, T: options.T });
      results.push({ id, ok: true, ...res, certified: false, functions: compiled.functions, symbols: compiled.symbols });
    } catch (e) {
      results.push({ id, ok: false, error: { code: e.code || 'E_UNKNOWN', message: e.message, detail: e.detail || null } });
    }
  }
  return results;
}
