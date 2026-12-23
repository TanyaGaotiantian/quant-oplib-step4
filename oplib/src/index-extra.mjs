import { compileFormula } from './ast.mjs';
import { describeCompiledTree } from './formula-tree.mjs';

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
  const expansion = options.includeTree ? describeCompiledTree(compiled,options) : undefined;
  const res = compiled.evaluate(data, options);
  return { ...res, ...(expansion && {expansion}), symbols: compiled.symbols, functions: compiled.functions, nodes: compiled.nodes, astJson: compiled.astJson };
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
      const expansion = options.includeTree ? describeCompiledTree(compiled,options) : undefined;
      const res = compiled.evaluate(data, { ...options, dates });
      results.push({ ok: true, ...res, ...(expansion && {expansion}), id, functions: compiled.functions, symbols: compiled.symbols });
    } catch (e) {
      results.push({ id, ok: false, error: { code: e.code || 'E_UNKNOWN', message: e.message, detail: e.detail || null } });
    }
  }
  return results;
}
