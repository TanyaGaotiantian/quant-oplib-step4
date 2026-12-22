import { create, parseDependencies } from 'mathjs';
import { compileFormula } from './ast.mjs';
import { OplibError } from './errors.mjs';
import { canonicalOperator, resolveOperator } from './ops/registry.mjs';

const exactParser = create(parseDependencies, { number: 'BigNumber' });

function children(node) {
  if (node.type === 'ConditionalNode') return [node.condition, node.trueExpr, node.falseExpr];
  if (node.type === 'ParenthesisNode') return [node.content];
  return node.args ?? [];
}

function traceValue(value) {
  if (Array.isArray(value)) return value.map(traceValue);
  return Number.isFinite(value) ? value : String(value);
}

export function certificationCandidates(formulas, columns, options) {
  let cellsLeft = options.maxTraceCells;
  return formulas.map(({ id, expr }) => {
    try {
      const compiled = compileFormula(expr, options);
      if (compiled.nodes > 256 || compiled.nodes * options.cells > cellsLeft) {
        throw new OplibError('E_CERT_LIMIT', 'candidate trace budget exceeded');
      }
      cellsLeft -= compiled.nodes * options.cells;
      const exact = exactParser.parse(expr);
      const nodes = [];
      const index = new Map();
      function visit(node, precise) {
        const args = children(node).map((child, i) => visit(child, children(precise)[i]));
        const id = nodes.length;
        const op = ({
          ConstantNode: 'constant', SymbolNode: 'symbol', ConditionalNode: 'ifelse', ParenthesisNode: 'identity',
          OperatorNode: node.fn === 'unaryMinus' ? 'neg' : node.fn === 'unaryPlus' ? 'identity' : node.op,
          FunctionNode: node.fn?.name,
        })[node.type];
        const entry = { id, op: op === '^' ? 'pow' : canonicalOperator(op), args };
        const definition = resolveOperator(entry.op);
        if (definition?.parameterConstraints.length) entry.parameters = definition.parameterConstraints;
        if (definition) entry.reference = definition.referenceImplementation.dispatch;
        if (node.type === 'ConstantNode') entry.literal = precise.value.toString();
        if (node.type === 'SymbolNode') entry.symbol = node.name;
        nodes.push(entry);
        index.set(node, id);
        return id;
      }
      const root = visit(compiled.ast, exact);
      const trace = [];
      const result = compiled.evaluate(columns, {
        T: options.T, dates: options.dates,
        trace: (node, value) => { trace[index.get(node)] = traceValue(value); },
      });
      return { id, ok: true, plan: { root, nodes }, trace, values: result.values };
    } catch (error) {
      return { id, ok: false, error: { code: error.code ?? 'E_CANDIDATE', message: error.message } };
    }
  });
}
