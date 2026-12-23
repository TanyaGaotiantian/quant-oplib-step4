import { OplibError } from './errors.mjs';
import { formatTimestamp, normalizeDates, parseTimestamp } from './dates.mjs';
import { resolveOperator } from './ops/registry.mjs';
import { cellAt, latest, PENDING, trackDependencies } from './time-dependencies.mjs';

export function availabilityRequired(options) {
  return options.purpose === 'backtest' || options.available_at != null
    || options.decision_at != null || options.computed_at != null;
}

function inputStamps(value, stamp) {
  if (Array.isArray(value)) {
    if (!Array.isArray(stamp) || value.length !== stamp.length) {
      throw new OplibError('E_BAD_TIME', 'availability must match input shape');
    }
    return value.map((v,i) => inputStamps(v,stamp[i]));
  }
  if (stamp == null && !Number.isFinite(value)) return PENDING;
  return parseTimestamp(stamp);
}

export function prepareAvailability(options, values, symbols, ctx) {
  if (!availabilityRequired(options)) return null;
  if (!options.available_at || typeof options.available_at !== 'object' || Array.isArray(options.available_at)
    || (options.purpose === 'backtest' && options.decision_at == null)) {
    throw new OplibError('E_NEED_AVAILABILITY', 'timed evaluation requires available_at and backtests require decision_at');
  }
  const dates = normalizeDates(options.dates,ctx.T);
  const inputs = new Map();
  for (const name of symbols) {
    if (!Object.hasOwn(values,name)) throw new OplibError('E_MISSING_DATA', `missing column ${name}`);
    if (!Object.hasOwn(options.available_at,name)) throw new OplibError('E_NEED_AVAILABILITY', `missing availability for ${name}`);
    inputs.set(name,inputStamps(values[name],options.available_at[name]));
  }
  const deadline = options.decision_at;
  if (Array.isArray(deadline) && deadline.length !== ctx.T) {
    throw new OplibError('E_BAD_TIME', 'decision timestamps must match dates');
  }
  const deadlines = Array.isArray(deadline) ? deadline.map(parseTimestamp)
    : Array(ctx.T).fill(deadline == null ? null : parseTimestamp(deadline));
  return { dates, inputs, deadlines, computed:options.computed_at == null ? null : parseTimestamp(options.computed_at) };
}

export function createAvailabilityTrace(config,ctx) {
  const slots = new Map();
  ctx.dateStamps = config.dates.map(parseTimestamp);
  return {
    capture(node,value) {
      let stamp;
      if (node.type === 'SymbolNode') stamp = config.inputs.get(node.name);
      else if (node.type === 'ConstantNode') stamp = null;
      else if (node.type === 'ParenthesisNode') stamp = slots.get(node.content).stamp;
      else {
        const conditional = node.type === 'ConditionalNode';
        const name = node.type === 'FunctionNode' ? node.fn.name : conditional ? 'ifelse' : null;
        const children = conditional ? [node.condition,node.trueExpr,node.falseExpr] : node.args;
        stamp = trackDependencies(name && resolveOperator(name),children.map(n=>slots.get(n)),value,ctx);
      }
      slots.set(node,{value,stamp});
    },
    finish(node,output) {
      const stamp = slots.get(node).stamp;
      const rows = output.values.map((row,t) => {
        const one = (value,j) => {
          let ready = latest(config.computed,cellAt(stamp,t,j));
          const deadline = config.deadlines[t];
          if (ready === null && Number.isFinite(value)) ready = parseTimestamp(config.dates[t]);
          const status = ready === PENDING ? 'AWAITING_DATA'
            : deadline != null && ready != null && ready > deadline ? 'LOOKAHEAD_ERROR'
              : Number.isFinite(value) ? 'OK' : 'NON_FINITE';
          return { date:config.dates[t], entity:j, status, value:status === 'OK' ? value : null,
            available_at:ready == null || ready === PENDING ? null : formatTimestamp(ready) };
        };
        return Array.isArray(row) ? row.map(one) : one(row,0);
      });
      const project = field => rows.map(row=>Array.isArray(row) ? row.map(cell=>cell[field]) : row[field]);
      return {...output, values:project('value'), available_at:project('available_at'),rows};
    },
  };
}
