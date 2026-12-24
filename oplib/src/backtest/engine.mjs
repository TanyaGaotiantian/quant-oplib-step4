// Deterministic AST execution engine for the unified backtest module.
// It executes the machine-readable AST produced by compiler.mjs.  Base numeric
// primitives and registered quant-oplib operators are reused from branch4;
// backtest-specific time alignment, segmentation, recursion and availability
// checks are structured control nodes (not new base operators).

import { OplibError } from '../errors.mjs';
import { OPS, resolveOperator, INFIX_OPERATORS } from '../ops/registry.mjs';
import { mapUnary, mapBinary, mapTernary, numOut } from '../util.mjs';
import { parseTimestamp } from '../dates.mjs';
import { neumaierSum, meanOf as subjectMeanOf, stdOf as subjectStdOf } from '../stats.mjs';

const isFiniteNum = (x) => typeof x === 'number' && Number.isFinite(x);
const isArray = Array.isArray;

function toFlatArray(v, name = 'value') {
  if (!isArray(v)) throw new OplibError('E_BAD_DATA', `${name} must be an array, got ${typeof v}`);
  if (v.length && isArray(v[0])) throw new OplibError('E_BAD_DATA', `${name} must be a one-dimensional series`);
  return v;
}

function strictFiniteArray(arr, name = 'series') {
  toFlatArray(arr, name);
  for (let i = 0; i < arr.length; i++) if (!isFiniteNum(arr[i])) return false;
  return true;
}

function meanOf(arr) {
  if (!arr.length) return NaN;
  for (const x of arr) if (!Number.isFinite(x)) return NaN;
  return subjectMeanOf(arr, 0, arr.length - 1);
}

function sampleStdOf(arr) {
  const n = arr.length;
  if (n < 2) return NaN;
  for (const x of arr) if (!Number.isFinite(x)) return NaN;
  return subjectStdOf(arr, 0, n - 1, 1);
}

function powSafe(a, b) {
  if (!isFiniteNum(a) || !isFiniteNum(b)) return NaN;
  if (a === 0 && b < 0) return NaN;
  if (a < 0 && !Number.isInteger(b)) return NaN;
  if (a === 0 && b === 0) return 1;
  return numOut(Math.pow(a, b));
}
function divideSafe(a, b) {
  if (!isFiniteNum(a) || !isFiniteNum(b) || b === 0) return NaN;
  return numOut(a / b);
}

function evalOperator(op, args, ctx = {}) {
  // Reuse the main project's production operator kernels and exact infix
  // semantics: arithmetic mirrors ast.mjs, all other infix operators dispatch to
  // the registered quant-oplib production kernels through resolveOperator().
  if (op === '+' || op === '-' || op === '*') {
    return mapBinary(args[0], args[1], (a, b) => {
      if (!isFiniteNum(a) || !isFiniteNum(b)) return NaN;
      const v = op === '+' ? a + b : op === '-' ? a - b : a * b;
      return numOut(v);
    });
  }
  const canonical = op === '^' ? 'pow' : op === 'if' ? 'ifelse' : INFIX_OPERATORS[op] ?? op;
  const def = resolveOperator(canonical);
  if (!def) throw new OplibError('E_FORBIDDEN_OP', `operator "${op}" is not registered in the main quant-oplib registry`);
  const n = args.length;
  if (def.minArgs !== null && n < def.minArgs) throw new OplibError('E_ARITY', `${canonical} expects at least ${def.minArgs} args, got ${n}`);
  if (def.maxArgs !== null && n > def.maxArgs) throw new OplibError('E_ARITY', `${canonical} expects at most ${def.maxArgs} args, got ${n}`);
  return def.fn(args, { T: ctx.T ?? null, N: ctx.N ?? null, dates: ctx.dates ?? null });
}
// Evaluate a concrete value slot (params may contain bound AST const nodes).
function resolveParam(v, ctx) {
  if (v && typeof v === 'object' && typeof v.type === 'string') return evalNode(v, ctx);
  if (isArray(v)) return v.map(x => resolveParam(x, ctx));
  if (v && typeof v === 'object') {
    const out = {};
    for (const [k, val] of Object.entries(v)) out[k] = resolveParam(val, ctx);
    return out;
  }
  return v;
}

// ---------- timestamp parsing / availability ----------
function parseTimestampValue(v) {
  // Use the main project's strict ISO timestamp parser (UTC nanoseconds BigInt,
  // supports timezone offsets) so backtest time alignment matches factor PIT rules.
  if (v === null || v === undefined || v === '') return { valid: false, missing: true };
  if (typeof v === 'number') return { valid: false, missing: false };
  try {
    return { valid: true, value: parseTimestamp(v), missing: false };
  } catch (e) {
    if (e instanceof OplibError && e.code === 'E_BAD_TIME') return { valid: false, missing: false };
    throw e;
  }
}
function compareTimestamps(a, b) {
  return a.value <= b.value;
}
function availabilitySingle(availableAt, decisionTimes, validMask, source = null) {
  const A = toFlatArray(availableAt, 'availableAt');
  const D = toFlatArray(decisionTimes, 'decisionTimes');
  if (A.length !== D.length) throw new OplibError('E_BAD_DATA', `availability length mismatch: availableAt=${A.length} decisionTimes=${D.length}`);
  const N = A.length;
  let validMaskArr = null;
  if (validMask !== null && validMask !== undefined && !Array.isArray(validMask)) {
    validMaskArr = null; // scalar mask not supported per source
  } else if (validMask !== null && validMask !== undefined) {
    validMaskArr = toFlatArray(validMask, 'validMask');
    if (validMaskArr.length !== N) throw new OplibError('E_BAD_DATA', `validMask length ${validMaskArr.length} != ${N}`);
  }
  if (N === 0) {
    return { value: NaN, N: 0, validCount: 0, missingTimestampCount: 0, unparseableCount: 0, lateCount: 0, lateTimestampCount: 0, violations: [], passed: false, rows: [] };
  }
  let validCount = 0, missingCount = 0, unparseableCount = 0, lateCount = 0;
  const violations = [];
  const rows = new Array(N);
  for (let t = 0; t < N; t++) {
    const pa = parseTimestampValue(A[t]);
    const pd = parseTimestampValue(D[t]);
    let maskOk = true;
    if (validMaskArr) {
      const m = validMaskArr[t];
      maskOk = (typeof m === 'number' && Number.isFinite(m) && m !== 0) || m === true;
    }
    const baseRow = { ...(source ? { source } : {}), index: t, date: typeof D[t] === 'string' ? D[t] : null, availableAt: A[t] ?? null, decisionTime: D[t] ?? null };
    if (pa.missing || !maskOk) {
      missingCount++;
      const v = { ...baseRow, reason: pa.missing ? 'missing_availableAt' : 'validMask_false' };
      violations.push(v); rows[t] = { ...v, status: 'MISSING_TIMESTAMP' };
      continue;
    }
    if (!pa.valid) {
      unparseableCount++;
      const v = { ...baseRow, reason: 'unparseable_availableAt' };
      violations.push(v); rows[t] = { ...v, status: 'UNPARSEABLE_TIMESTAMP' };
      continue;
    }
    if (pd.missing || !pd.valid) {
      unparseableCount++;
      const v = { ...baseRow, reason: pd.missing ? 'missing_decisionTime' : 'unparseable_decisionTime' };
      violations.push(v); rows[t] = { ...v, status: 'INVALID_DECISION_TIME' };
      continue;
    }
    if (!compareTimestamps(pa, pd)) {
      lateCount++;
      const v = { ...baseRow, reason: 'available_after_decision' };
      violations.push(v); rows[t] = { ...v, status: 'LOOKAHEAD_ERROR' };
      continue;
    }
    validCount++;
    rows[t] = { ...baseRow, status: 'OK' };
  }
  return {
    value: validCount / N, N, validCount,
    missingTimestampCount: missingCount, unparseableCount,
    lateCount, lateTimestampCount: lateCount, violations,
    passed: missingCount === 0 && unparseableCount === 0 && lateCount === 0 && validCount === N,
    rows,
  };
}

function availabilityControl(availableAt, decisionTimes, validMask) {
  // Per-data-source availability map {source: timestamps}: check every actually
  // used source separately and aggregate counts/ratio over all inspected records.
  if (availableAt && typeof availableAt === 'object' && !Array.isArray(availableAt)) {
    if (!Array.isArray(decisionTimes)) throw new OplibError('E_BAD_TIME', 'decisionTimes must be an array for multi-source availability');
    const sources = Object.keys(availableAt);
    let N = 0, validCount = 0, missingTimestampCount = 0, unparseableCount = 0, lateCount = 0;
    const violations = [], rows = [];
    const bySource = {};
    for (const source of sources) {
      const arr = availableAt[source];
      if (!Array.isArray(arr)) {
        const affected = decisionTimes.length;
        N += affected; missingTimestampCount += affected;
        const v = { source, index: null, availableAt: null, decisionTime: null, reason: 'missing_availability_for_source', affectedRecords: affected };
        violations.push(v);
        bySource[source] = { passed: false, reason: 'missing_availability_for_source', affectedRecords: affected };
        continue;
      }
      if (arr.length !== decisionTimes.length) {
        const affected = arr.length;
        N += affected; missingTimestampCount += affected;
        const v = { source, index: null, availableAt: null, decisionTime: null, reason: 'availability_length_mismatch', expected: decisionTimes.length, got: arr.length, affectedRecords: affected };
        violations.push(v);
        bySource[source] = { passed: false, reason: 'availability_length_mismatch' };
        continue;
      }
      const rep = availabilitySingle(arr, decisionTimes, validMask, source);
      N += rep.N; validCount += rep.validCount;
      missingTimestampCount += rep.missingTimestampCount;
      unparseableCount += rep.unparseableCount;
      lateCount += rep.lateCount;
      violations.push(...rep.violations);
      rows.push(...rep.rows);
      bySource[source] = { passed: rep.passed, value: rep.value, N: rep.N, validCount: rep.validCount,
        missingTimestampCount: rep.missingTimestampCount, unparseableCount: rep.unparseableCount, lateCount: rep.lateCount };
    }
    return {
      value: N ? validCount / N : NaN, N, validCount,
      missingTimestampCount, unparseableCount, lateCount, lateTimestampCount: lateCount,
      violations, passed: violations.length === 0 && validCount === N, rows, bySource,
    };
  }
  return availabilitySingle(availableAt, decisionTimes, validMask, null);
}
// ---------- segmentation / run lengths ----------
function runLengthsControl(indicator, includeZero) {
  const arr = toFlatArray(indicator, 'indicator');
  if (!arr.length) return [];
  if (!strictFiniteArray(arr, 'indicator')) return NaN;
  const flags = arr.map(v => v !== 0);
  const lengths = [];
  if (includeZero) {
    let curLen = 1;
    for (let i = 1; i < flags.length; i++) {
      if (flags[i] === flags[i - 1]) curLen++;
      else { lengths.push(curLen); curLen = 1; }
    }
    lengths.push(curLen);
  } else {
    let cur = 0;
    for (let i = 0; i < flags.length; i++) {
      if (flags[i]) cur++;
      else if (cur > 0) { lengths.push(cur); cur = 0; }
    }
    if (cur > 0) lengths.push(cur);
  }
  return lengths;
}

// ---------- market/benchmark controls ----------
function simpleReturns(price) {
  const p = toFlatArray(price, 'price');
  const out = new Array(Math.max(0, p.length - 1));
  for (let i = 0; i < p.length - 1; i++) {
    if (isFiniteNum(p[i]) && isFiniteNum(p[i + 1]) && p[i] !== 0) out[i] = numOut(p[i + 1] / p[i] - 1);
    else out[i] = NaN;
  }
  return out;
}

function normalizeAssetReturns(arg, K, name = 'assetReturns') {
  // Accept period-major [N][K] matrix or object {byPeriod|byAsset}.
  if (arg && typeof arg === 'object' && !isArray(arg)) {
    if (isArray(arg.byPeriod)) arg = arg.byPeriod;
    else if (isArray(arg.byAsset)) {
      const ba = arg.byAsset;
      if (!ba.length) return [];
      const N = ba[0].length;
      const out = [];
      for (let t = 0; t < N; t++) out.push(ba.map(row => row[t]));
      return out;
    }
  }
  if (!isArray(arg)) throw new OplibError('E_BAD_DATA', `${name} must be a matrix`);
  if (!arg.length) return [];
  if (!isArray(arg[0])) throw new OplibError('E_BAD_DATA', `${name} must be a 2D [periods][assets] matrix`);
  if (arg[0].length !== K) {
    // maybe [K][N] column-major; accept only if number of rows == K
    if (arg.length === K && isArray(arg[0])) {
      const N = arg[0].length;
      const out = [];
      for (let t = 0; t < N; t++) out.push(arg.map(row => row[t]));
      return out;
    }
    throw new OplibError('E_BAD_DATA', `${name} asset count ${arg[0].length} != weights length ${K}`);
  }
  for (const row of arg) if (!isArray(row) || row.length !== K) throw new OplibError('E_BAD_DATA', `${name} ragged matrix`);
  return arg;
}

function fixedWeightReturns(weightsArg, assetReturnsArg) {
  const w = toFlatArray(weightsArg, 'weights');
  const K = w.length;
  if (!K) throw new OplibError('E_BAD_CONFIG', 'fixed_weight_returns requires non-empty weights');
  if (!strictFiniteArray(w, 'weights')) throw new OplibError('E_BAD_CONFIG', 'fixed_weight_returns weights must be finite');
  let ws = 0; for (const x of w) ws += x;
  if (Math.abs(ws - 1) > 1e-9) throw new OplibError('E_BAD_CONFIG', `FIXED_WEIGHT weight sum must equal 1 (got ${ws})`);
  const rows = normalizeAssetReturns(assetReturnsArg, K);
  const out = new Array(rows.length);
  for (let t = 0; t < rows.length; t++) {
    const row = rows[t];
    let s = 0, ok = true;
    for (let k = 0; k < K; k++) {
      if (!isFiniteNum(row[k])) { ok = false; break; }
      s += w[k] * row[k];
    }
    out[t] = ok ? numOut(s) : NaN;
  }
  return out;
}

function initialPortfolioReturns(initialWeightsArg, assetReturnsArg) {
  const w0 = toFlatArray(initialWeightsArg, 'initialWeights');
  const K = w0.length;
  if (!K) throw new OplibError('E_BAD_CONFIG', 'initial_portfolio_returns requires non-empty initialWeights');
  if (!strictFiniteArray(w0, 'initialWeights')) throw new OplibError('E_BAD_CONFIG', 'initialWeights must be finite');
  let ws = 0; for (const x of w0) ws += x;
  if (Math.abs(ws - 1) > 1e-9) throw new OplibError('E_BAD_CONFIG', `INITIAL_PORTFOLIO initialWeights sum must equal 1 (got ${ws})`);
  const rows = normalizeAssetReturns(assetReturnsArg, K);
  const out = new Array(rows.length);
  let W = w0.slice();
  for (let t = 0; t < rows.length; t++) {
    const row = rows[t];
    let ok = true;
    for (let k = 0; k < K; k++) if (!isFiniteNum(row[k]) || !isFiniteNum(W[k])) { ok = false; break; }
    if (!ok) { out[t] = NaN; W = new Array(K).fill(NaN); continue; }
    let ret = 0;
    for (let k = 0; k < K; k++) ret += W[k] * row[k];
    let gross = 0;
    for (let k = 0; k < K; k++) gross += W[k] * (1 + row[k]);
    if (!isFiniteNum(gross) || gross <= 0) { out[t] = NaN; W = new Array(K).fill(NaN); continue; }
    out[t] = numOut(ret);
    W = W.map((wk, k) => wk * (1 + row[k]) / gross);
  }
  return out;
}

// ---------- trading simulation control ----------
function dateKeyFromDate(dt, mode) {
  const y = dt.getUTCFullYear(), m = dt.getUTCMonth() + 1, day = dt.getUTCDate();
  if (mode === 'MONTHLY') return `${y}-${String(m).padStart(2, '0')}`;
  if (mode === 'WEEKLY') {
    const dow = (dt.getUTCDay() + 6) % 7; // Monday=0
    const monday = new Date(Date.UTC(y, m - 1, day - dow));
    return `W${monday.toISOString().slice(0, 10)}`;
  }
  return `${y}-${String(m).padStart(2, '0')}-${String(day).padStart(2, '0')}`;
}
function normDateKey(d, mode) {
  let stamp;
  try {
    stamp = parseTimestamp(d);
  } catch (e) {
    throw new OplibError('E_BAD_TIME', `invalid date value ${JSON.stringify(d)}; expected ISO date/timestamp`);
  }
  // parseTimestamp returns UTC nanoseconds as BigInt; derive UTC calendar fields.
  const ms = Number((stamp - ((stamp % 1_000_000_000n) + 1_000_000_000n) % 1_000_000_000n) / 1_000_000n);
  const dt = new Date(ms);
  if (Number.isNaN(dt.getTime())) throw new OplibError('E_BAD_TIME', `invalid date value ${JSON.stringify(d)}`);
  return dateKeyFromDate(dt, mode);
}
function applyRebalance(signal, dates, mode) {
  const sig = toFlatArray(signal, 'signal');
  if (mode === 'DAILY') return sig.slice();
  if (!isArray(dates)) throw new OplibError('E_BAD_CONFIG', `rebalance ${mode} requires dates`);
  const dt = toFlatArray(dates, 'dates');
  if (dt.length !== sig.length) throw new OplibError('E_BAD_DATA', `dates length ${dt.length} != signal length ${sig.length}`);
  const out = new Array(sig.length);
  let lastKey = null, cur = NaN;
  for (let i = 0; i < sig.length; i++) {
    const key = normDateKey(dt[i], mode);
    if (i === 0 || key !== lastKey) { cur = sig[i]; lastKey = key; }
    out[i] = cur;
  }
  return out;
}
function clipPosition(x, mode, leverage) {
  if (!isFiniteNum(x)) return NaN;
  if (mode === 'LONG_ONLY') { const hi = isFiniteNum(leverage) && leverage >= 0 ? leverage : 1; return Math.min(hi, Math.max(0, x)); }
  if (mode === 'LONG_SHORT') { const hi = isFiniteNum(leverage) && leverage >= 0 ? leverage : 1; return Math.min(hi, Math.max(-hi, x)); }
  if (mode === 'CONTINUOUS') return x;
  throw new OplibError('E_BAD_CONFIG', `unknown position regime ${mode}`);
}
function costRateForDelta(delta, costCfg) {
  if (!isFiniteNum(delta)) return NaN;
  const mode = costCfg.mode || 'ZERO_COST';
  if (mode === 'ZERO_COST') return 0;
  if (mode === 'PROPORTIONAL') {
    const rate = costCfg.rate;
    if (!isFiniteNum(rate) || rate < 0 || rate > 1) throw new OplibError('E_BAD_CONFIG', 'PROPORTIONAL cost requires 0<=rate<=1');
    return numOut(Math.abs(delta) * rate);
  }
  if (mode === 'ASYMMETRIC') {
    const buy = costCfg.buyRate, sell = costCfg.sellRate;
    if (!isFiniteNum(buy) || !isFiniteNum(sell) || buy < 0 || buy > 1 || sell < 0 || sell > 1) throw new OplibError('E_BAD_CONFIG', 'ASYMMETRIC cost requires 0<=buyRate,sellRate<=1');
    return delta > 0 ? numOut(delta * buy) : numOut(-delta * sell);
  }
  throw new OplibError('E_BAD_CONFIG', `unknown cost regime ${mode}`);
}
function exitFeeRate(position, costCfg) {
  if (!isFiniteNum(position) || position === 0) return 0;
  const mode = costCfg.mode || 'ZERO_COST';
  if (mode === 'ZERO_COST') return 0;
  if (mode === 'PROPORTIONAL') return costCfg.rate;
  if (mode === 'ASYMMETRIC') return position > 0 ? costCfg.sellRate : costCfg.buyRate;
  throw new OplibError('E_BAD_CONFIG', `unknown cost regime ${mode}`);
}

function simulateTradingControl(args, params, ctx) {
  const [signalArg, closeArg, openArg, assetReturnsArg, datesArg, cashReturnsArg] = args;
  const p = resolveParam(params, ctx);
  const execution = p.execution || 'SAME_CLOSE';
  const positionMode = p.positionRegime || 'LONG_ONLY';
  const leverage = p.leverage;
  const rebalance = p.rebalance || 'DAILY';
  const costCfg = p.cost || { mode: 'ZERO_COST' };
  const cashCfg = p.cash || { mode: 'ZERO_RETURN' };
  const endCfg = p.end || { mode: 'MARK_TO_MARKET' };
  const A = p.A;

  const signal = toFlatArray(signalArg, 'signal');
  const hasClose = isArray(closeArg);
  const hasReturns = isArray(assetReturnsArg);
  let N, closePrices = null, openPrices = null, assetReturns = null;
  if (hasClose) {
    closePrices = toFlatArray(closeArg, 'closePrices');
    if (closePrices.length < 2) throw new OplibError('E_BAD_DATA', 'closePrices requires at least 2 rows');
    N = closePrices.length - 1;
    if (signal.length !== closePrices.length) throw new OplibError('E_BAD_DATA', `signal length ${signal.length} must equal closePrices length ${closePrices.length} in price mode`);
    assetReturns = new Array(N);
    for (let t = 1; t <= N; t++) {
      const a = closePrices[t - 1], b = closePrices[t];
      assetReturns[t - 1] = (isFiniteNum(a) && isFiniteNum(b) && a !== 0) ? numOut(b / a - 1) : NaN;
    }
    if (isArray(openArg)) {
      openPrices = toFlatArray(openArg, 'openPrices');
      if (openPrices.length !== closePrices.length) throw new OplibError('E_BAD_DATA', `openPrices length ${openPrices.length} != closePrices length ${closePrices.length}`);
    }
    if (hasReturns) {
      const ar = toFlatArray(assetReturnsArg, 'assetReturns');
      if (ar.length !== N) throw new OplibError('E_BAD_DATA', `assetReturns length ${ar.length} != N=${N}`);
      assetReturns = ar.slice();
    }
  } else if (hasReturns) {
    assetReturns = toFlatArray(assetReturnsArg, 'assetReturns').slice();
    N = assetReturns.length;
    if (signal.length !== N + 1 && signal.length !== N) {
      throw new OplibError('E_BAD_DATA', `signal length ${signal.length} must be N+1 (${N + 1}) or N (${N}) in return mode`);
    }
  } else {
    throw new OplibError('E_BAD_CONFIG', 'simulate_trading requires closePrices or assetReturns');
  }
  if (execution === 'NEXT_OPEN') {
    if (!hasClose || !openPrices) throw new OplibError('E_BAD_CONFIG', 'NEXT_OPEN execution requires closePrices and openPrices');
    if (cashCfg.mode === 'INTEREST_RETURN' && !p.allowUnconfirmedCombos) throw new OplibError('E_BAD_CONFIG', 'NEXT_OPEN + INTEREST_RETURN is not yet confirmed; set allowUnconfirmedCombos=true or use ZERO_RETURN');
  }
  if (N <= 0) throw new OplibError('E_BAD_DATA', 'simulation requires at least one return period');

  // Prepare decision signal aligned to price rows 0..N (or return periods when no price)
  let decisionSignal = signal;
  let decisionDates = isArray(datesArg) ? toFlatArray(datesArg, 'dates') : null;
  if (signal.length === N && !hasClose) {
    // direct return mode: add an implicit initial decision slot before period 1
    decisionSignal = [0, ...signal];
    if (decisionDates) decisionDates = [decisionDates[0], ...decisionDates];
  }
  const scheduledSignal = applyRebalance(decisionSignal, decisionDates, rebalance);

  // cash per-period return for periods 1..N
  let cashReturns = new Array(N).fill(0);
  if (cashCfg.mode === 'INTEREST_RETURN') {
    if (isArray(cashReturnsArg)) {
      const q = toFlatArray(cashReturnsArg, 'cashReturns');
      if (q.length === N) cashReturns = q.slice();
      else if (q.length === N + 1) cashReturns = q.slice(1);
      else throw new OplibError('E_BAD_DATA', `cashReturns length ${q.length} must be N (${N}) or N+1 (${N + 1})`);
    } else if (isFiniteNum(cashCfg.annualRate) && isFiniteNum(A) && A > 0) {
      const q = Math.pow(1 + cashCfg.annualRate, 1 / A) - 1;
      cashReturns = new Array(N).fill(numOut(q));
    } else throw new OplibError('E_BAD_CONFIG', 'INTEREST_RETURN requires cashReturns or annualRate and A');
  }

  const positions = new Array(N);
  const returns = new Array(N);
  const nav = new Array(N + 1); nav[0] = 1;
  const turnover = new Array(N);
  const costSeries = new Array(N);
  const grossReturns = new Array(N);
  let prevW = 0;
  let trades = 0;

  for (let t = 1; t <= N; t++) {
    const idx = t - 1;
    let w;
    if (execution === 'SAME_CLOSE' || execution === 'NEXT_OPEN') {
      w = clipPosition(scheduledSignal[t - 1], positionMode, leverage);
    } else if (execution === 'NEXT_CLOSE') {
      w = t >= 2 ? clipPosition(scheduledSignal[t - 2], positionMode, leverage) : clipPosition(0, positionMode, leverage);
    } else throw new OplibError('E_BAD_CONFIG', `unknown execution regime ${execution}`);
    positions[idx] = w;
    const delta = w - prevW;
    const costRate = costRateForDelta(delta, costCfg);
    turnover[idx] = isFiniteNum(delta) ? numOut(Math.abs(delta)) : NaN;
    costSeries[idx] = costRate;
    if (isFiniteNum(delta) && delta !== 0) trades++;
    const r = assetReturns[idx];
    const prevNav = nav[t - 1];
    let gross, navAfterCost;
    if (execution === 'NEXT_OPEN') {
      const oldW = prevW;
      const cPrev = closePrices[t - 1], oNow = openPrices[t], cNow = closePrices[t];
      // For t=1, oldW is 0 so overnight term is irrelevant; still guard invalid prices.
      const rOn = (isFiniteNum(cPrev) && isFiniteNum(oNow) && cPrev !== 0) ? oNow / cPrev - 1 : NaN;
      const rId = (isFiniteNum(oNow) && isFiniteNum(cNow) && oNow !== 0) ? cNow / oNow - 1 : NaN;
      if (!isFiniteNum(oldW) || !isFiniteNum(w)) {
        grossReturns[idx] = NaN; returns[idx] = NaN; nav[t] = NaN; prevW = w; continue;
      }
      const onFactor = t === 1 ? 1 : (1 + oldW * rOn);
      const idFactor = (1 + w * rId);
      grossReturns[idx] = numOut(onFactor * idFactor - 1);
      if (!isFiniteNum(prevNav) || !isFiniteNum(costRate) || !isFiniteNum(costRate) || (1 - costRate) <= 0) {
        navAfterCost = NaN;
      } else {
        navAfterCost = prevNav * onFactor * (1 - costRate);
      }
      const navNow = navAfterCost * idFactor;
      nav[t] = numOut(navNow);
      returns[idx] = (isFiniteNum(prevNav) && prevNav !== 0 && isFiniteNum(navNow)) ? numOut(navNow / prevNav - 1) : NaN;
    } else {
      const q = cashReturns[idx];
      gross = (isFiniteNum(w) && isFiniteNum(r) && isFiniteNum(q)) ? (w * r + (1 - w) * q) : NaN;
      grossReturns[idx] = numOut(gross);
      if (!isFiniteNum(prevNav) || !isFiniteNum(costRate) || (1 - costRate) <= 0 || !isFiniteNum(gross)) {
        nav[t] = NaN; returns[idx] = NaN; prevW = w; continue;
      }
      navAfterCost = prevNav * (1 - costRate);
      const navNow = navAfterCost * (1 + gross);
      nav[t] = numOut(navNow);
      returns[idx] = (prevNav !== 0 && isFiniteNum(navNow)) ? numOut(navNow / prevNav - 1) : NaN;
    }
    prevW = w;
  }

  // end regime
  let finalNav = nav[N];
  let finalPosition = prevW;
  if (endCfg.mode === 'FORCE_CLOSE') {
    const rate = isFiniteNum(endCfg.feeRate) ? endCfg.feeRate : exitFeeRate(prevW, costCfg);
    const exitCostRate = isFiniteNum(prevW) ? Math.abs(prevW) * rate : NaN;
    if (isFiniteNum(finalNav) && isFiniteNum(exitCostRate) && (1 - exitCostRate) > 0) {
      finalNav = numOut(finalNav * (1 - exitCostRate));
      nav[N] = finalNav;
      if (N >= 2 && isFiniteNum(nav[N - 1]) && nav[N - 1] !== 0) {
        returns[N - 1] = numOut(finalNav / nav[N - 1] - 1);
      } else if (N === 1) {
        returns[0] = numOut(finalNav - 1);
      }
    } else {
      finalNav = NaN; nav[N] = NaN; returns[N - 1] = NaN;
    }
    finalPosition = 0;
  }

  return {
    position: positions,
    returns,
    nav,
    turnover,
    costSeries,
    grossReturns,
    finalNav,
    finalPosition,
    trades,
    N,
    assetReturns,
  };
}

function winRatioControl(position, returns, mode, tradeReturns) {
  const w = toFlatArray(position, 'position');
  const r = toFlatArray(returns, 'returns');
  const m = typeof mode === 'string' ? mode : String(mode);
  if (m === 'HOLDING_PERIOD') {
    if (w.length !== r.length) throw new OplibError('E_BAD_DATA', `position length ${w.length} != returns length ${r.length}`);
    if (!w.length) return NaN;
    if (!strictFiniteArray(w, 'position') || !strictFiniteArray(r, 'returns')) return NaN;
    let denom = 0, num = 0;
    for (let i = 0; i < w.length; i++) {
      if (w[i] !== 0) { denom++; if (r[i] > 0) num++; }
    }
    return denom === 0 ? NaN : num / denom;
  }
  if (m === 'ALL_PERIOD') {
    if (!r.length) return NaN;
    if (!strictFiniteArray(r, 'returns')) return NaN;
    let num = 0;
    for (const x of r) if (x > 0) num++;
    return num / r.length;
  }
  if (m === 'TRADE_LEVEL') {
    if (tradeReturns === null || tradeReturns === undefined) {
      throw new OplibError('E_BAD_CONFIG', 'TRADE_LEVEL win rate requires tradeReturns');
    }
    const tr = toFlatArray(tradeReturns, 'tradeReturns');
    if (!tr.length) return NaN;
    if (!strictFiniteArray(tr, 'tradeReturns')) return NaN;
    let num = 0; for (const x of tr) if (x > 0) num++;
    return num / tr.length;
  }
  throw new OplibError('E_BAD_CONFIG', `unknown win rate mode ${m}`);
}

function maxDrawdownControl(navArg) {
  const nav = toFlatArray(navArg, 'nav');
  if (nav.length < 2) return NaN;
  if (!strictFiniteArray(nav, 'nav')) return NaN;
  let peak = -Infinity, mdd = 0;
  for (const v of nav) {
    if (v > peak) peak = v;
    if (!isFiniteNum(peak) || peak <= 0) return NaN;
    const dd = 1 - v / peak;
    if (!isFiniteNum(dd)) return NaN;
    if (dd > mdd) mdd = dd;
  }
  return numOut(mdd);
}


// ---------- named structured control nodes (review specification) ----------
function asofAlignControl(valuesArg, availableAtArg, decisionTimesArg, params) {
  if (valuesArg === null || valuesArg === undefined) return null;
  const values = toFlatArray(valuesArg, 'values');
  if (!isArray(availableAtArg) || !isArray(decisionTimesArg)) return values.slice();
  let avail = availableAtArg;
  if (avail && typeof avail === 'object' && !isArray(avail)) {
    const aliases = {
      closePriceSource: ['closePriceSource', 'closePrices', 'close', 'price'],
      closePrices: ['closePrices', 'close', 'price'],
      price: ['price', 'closePrices', 'close'],
      indexLevel: ['indexLevel', 'benchmarkIndex'],
      benchmarkIndex: ['benchmarkIndex', 'indexLevel'],
      returns: ['returns', 'strategyReturns'],
      strategyReturns: ['strategyReturns', 'returns'],
    };
    const src = params && params.source;
    let resolved = null;
    for (const key of (aliases[src] || [src])) if (key && isArray(avail[key])) { resolved = avail[key]; break; }
    if (resolved) avail = resolved;
    else return values.slice();
  }
  if (!isArray(avail) || avail.length !== values.length) return values.slice();
  const decisions = decisionTimesArg;
  const obs = avail.map(parseTimestampValue);
  const out = new Array(decisions.length);
  for (let t = 0; t < decisions.length; t++) {
    const pd = parseTimestampValue(decisions[t]);
    if (!pd.valid) { out[t] = NaN; continue; }
    let bestIdx = -1, bestVal = null;
    for (let i = 0; i < obs.length; i++) {
      const po = obs[i];
      if (!po.valid) continue;
      if (po.value <= pd.value) {
        if (bestIdx === -1 || po.value > bestVal || (po.value === bestVal && i > bestIdx)) { bestIdx = i; bestVal = po.value; }
      }
    }
    out[t] = bestIdx === -1 ? NaN : values[bestIdx];
  }
  return out;
}

function rebalanceMaskControl(datesArg, referenceArg, params) {
  const ref = toFlatArray(referenceArg, 'reference');
  const n = ref.length;
  const mode = (params && params.mode) || 'DAILY';
  if (mode === 'DAILY') return new Array(n).fill(1);
  if (!isArray(datesArg)) throw new OplibError('E_BAD_CONFIG', `rebalance ${mode} requires dates`);
  const dates = toFlatArray(datesArg, 'dates');
  if (dates.length !== n) throw new OplibError('E_BAD_DATA', `dates length ${dates.length} != reference length ${n}`);
  const out = new Array(n);
  let lastKey = null;
  let prevStamp = null;
  for (let i = 0; i < n; i++) {
    let stamp;
    try { stamp = parseTimestamp(dates[i]); } catch (e) { throw new OplibError('E_BAD_TIME', `invalid date value ${JSON.stringify(dates[i])}`); }
    if (prevStamp !== null && stamp <= prevStamp) throw new OplibError('E_BAD_TIME', 'rebalance dates must be strictly increasing');
    prevStamp = stamp;
    const key = normDateKey(dates[i], mode);
    if (i === 0 || key !== lastKey) { out[i] = 1; lastKey = key; } else out[i] = 0;
  }
  return out;
}

function executionAlignControl(args, params) {
  const target = toFlatArray(args[0], 'target');
  const closePrices = isArray(args[1]) ? toFlatArray(args[1], 'closePrices') : null;
  const openPrices = isArray(args[2]) ? toFlatArray(args[2], 'openPrices') : null;
  let assetReturns = isArray(args[3]) ? args[3] : null;
  const mode = (params && params.mode) || 'SAME_CLOSE';
  if (assetReturns && assetReturns.length && isArray(assetReturns[0])) throw new OplibError('E_BAD_DATA', 'single-asset simulation assetReturns must be 1D; use precomputed mode with strategyReturns for multi-asset benchmarks');
  let N, effectiveTarget = target, periodReturns;
  if (closePrices) {
    N = closePrices.length - 1;
    if (target.length !== closePrices.length) throw new OplibError('E_BAD_DATA', `target length ${target.length} must equal closePrices length ${closePrices.length}`);
    if (!assetReturns) {
      periodReturns = new Array(N);
      for (let i = 0; i < N; i++) {
        const a = closePrices[i], b = closePrices[i + 1];
        periodReturns[i] = (isFiniteNum(a) && isFiniteNum(b) && a !== 0) ? numOut(b / a - 1) : NaN;
      }
    } else {
      if (assetReturns.length !== N) throw new OplibError('E_BAD_DATA', `assetReturns length ${assetReturns.length} != N=${N}`);
      periodReturns = assetReturns.slice();
    }
  } else if (assetReturns) {
    N = assetReturns.length;
    periodReturns = assetReturns.slice();
    if (target.length === N) effectiveTarget = [0, ...target];
    else if (target.length !== N + 1) throw new OplibError('E_BAD_DATA', `target length ${target.length} must be N or N+1 (${N}/${N + 1}) in return mode`);
  } else {
    throw new OplibError('E_BAD_CONFIG', 'EXECUTION_ALIGN requires closePrices or assetReturns');
  }
  if (N <= 0) throw new OplibError('E_BAD_DATA', 'EXECUTION_ALIGN requires at least one return period');
  const overnightPosition = new Array(N).fill(0);
  const position = new Array(N);
  for (let i = 0; i < N; i++) {
    let w;
    if (mode === 'SAME_CLOSE' || mode === 'NEXT_OPEN') w = effectiveTarget[i];
    else if (mode === 'NEXT_CLOSE') w = i >= 1 ? effectiveTarget[i - 1] : 0;
    else throw new OplibError('E_BAD_CONFIG', `unknown execution regime ${mode}`);
    position[i] = w;
    overnightPosition[i] = mode === 'NEXT_OPEN' && i >= 1 ? position[i - 1] : 0;
  }
  const overnightReturns = new Array(N).fill(NaN);
  const intradayReturns = new Array(N).fill(NaN);
  if (mode === 'NEXT_OPEN') {
    if (!closePrices || !openPrices) throw new OplibError('E_BAD_CONFIG', 'NEXT_OPEN execution requires closePrices and openPrices');
    if (openPrices.length !== closePrices.length) throw new OplibError('E_BAD_DATA', `openPrices length ${openPrices.length} != closePrices length ${closePrices.length}`);
    overnightReturns[0] = 0;
    for (let i = 0; i < N; i++) {
      if (i >= 1) {
        const cPrev = closePrices[i], oNow = openPrices[i + 1];
        overnightReturns[i] = (isFiniteNum(cPrev) && isFiniteNum(oNow) && cPrev !== 0) ? numOut(oNow / cPrev - 1) : NaN;
      }
      const oNow = openPrices[i + 1], cNow = closePrices[i + 1];
      intradayReturns[i] = (isFiniteNum(oNow) && isFiniteNum(cNow) && oNow !== 0) ? numOut(cNow / oNow - 1) : NaN;
    }
  }
  return { position, overnightPosition, intradayPosition: position.slice(), periodReturns, overnightReturns, intradayReturns, N, mode };
}

function getFieldControl(obj, name) {
  if (!obj || typeof obj !== 'object' || !(name in obj)) throw new OplibError('E_BAD_DATA', `field "${name}" is not available in structured control output`);
  return obj[name];
}

function scanControl(args, params, ctx) {
  const p = params || {};
  const inputNames = p.inputNames || args.map((_, i) => `x${i}`);
  const initState = p.initState || {};
  const update = p.update;
  if (!update || typeof update !== 'object' || !Object.keys(update).length) throw new OplibError('E_BAD_CONFIG', 'SCAN requires params.update state transition expressions');
  const stateNames = p.stateNames || Object.keys(update);
  const outputs = p.outputs || Object.keys(update);
  if (p.length !== undefined) {
    // fixed length supplied by caller
  }
  let N;
  if (Number.isInteger(p.length)) N = p.length;
  else {
    const lenIdx = Number.isInteger(p.lengthInput) ? p.lengthInput : 0;
    const ref = args[lenIdx];
    if (isArray(ref)) N = ref.length;
    else {
      const found = args.find(a => isArray(a));
      if (!found) throw new OplibError('E_BAD_CONFIG', 'SCAN requires at least one array input or params.length');
      N = found.length;
    }
  }
  const getInput = (i, t) => {
    const v = args[i];
    if (v === null || v === undefined) return NaN;
    if (typeof v === 'number') return v;
    if (isArray(v)) {
      if (v.length === N) return v[t];
      if (v.length === N + 1) return v[t + 1];
      if (v.length === 1) return v[0];
      throw new OplibError('E_BAD_DATA', `SCAN input ${inputNames[i]} length ${v.length} incompatible with N=${N}`);
    }
    throw new OplibError('E_BAD_DATA', `SCAN input ${inputNames[i]} must be scalar or array`);
  };
  const state = {};
  for (const k of Object.keys(update)) state[k] = Object.prototype.hasOwnProperty.call(initState, k) ? initState[k] : 0;
  for (const k of stateNames) if (!(k in state)) state[k] = Object.prototype.hasOwnProperty.call(initState, k) ? initState[k] : 0;
  const order = Array.isArray(p.updateOrder) && p.updateOrder.length ? p.updateOrder : Object.keys(update);
  for (const k of order) if (!(k in update)) throw new OplibError('E_BAD_CONFIG', `SCAN updateOrder references unknown state ${k}`);
  for (const k of Object.keys(update)) if (!order.includes(k)) order.push(k);
  const includeInitial = p.includeInitial === true;
  const initial = { ...state };
  const out = {};
  for (const k of outputs) {
    out[k] = new Array(includeInitial ? N + 1 : N).fill(NaN);
    if (includeInitial) out[k][0] = Object.prototype.hasOwnProperty.call(initial, k) ? initial[k] : NaN;
  }
  const offset = includeInitial ? 1 : 0;
  let stopped = false;
  for (let t = 0; t < N; t++) {
    if (stopped) break;
    const env = { t_index: t, N };
    for (const k of Object.keys(state)) { env[`prev_${k}`] = state[k]; env[`cur_${k}`] = state[k]; }
    for (let i = 0; i < args.length; i++) env[`x_${inputNames[i]}`] = getInput(i, t);
    for (const k of order) {
      const expr = update[k];
      // SCAN step expressions use a fresh cache for every time step and state
      // context so cached stateful expressions can never leak across periods.
      const stepCtx = { symbols: env, shared: ctx.shared || {}, cache: {}, stats: ctx.stats || null, T: 1, N: 1, dates: null };
      let v;
      try { v = evalNode(expr, stepCtx); } catch (e) { throw new OplibError(e.code || 'E_OPERATOR_RUNTIME', `SCAN update ${k} failed: ${e.message}`); }
      if (isArray(v)) throw new OplibError('E_OPERATOR_RUNTIME', `SCAN update ${k} must evaluate to a scalar`);
      state[k] = v;
      env[`cur_${k}`] = v;
    }
    if (p.stopOnNonFinite === true && Object.values(state).some(v => !isFiniteNum(v))) {
      for (const k of outputs) out[k][t + offset] = NaN;
      stopped = true;
      break;
    }
    for (const k of outputs) {
      const v = state[k];
      out[k][t + offset] = (typeof v === 'number' && !Number.isNaN(v)) ? numOut(v) : NaN;
    }
  }
  return out;
}

function stateTransitionControl(positionArg, params) {
  const w = toFlatArray(positionArg, 'position');
  const n = w.length;
  const arrays = { open: new Array(n), close: new Array(n), reverse: new Array(n), hold: new Array(n), change: new Array(n) };
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const cur = w[i];
    if (!isFiniteNum(cur) || !isFiniteNum(prev)) {
      for (const k of Object.keys(arrays)) arrays[k][i] = NaN;
      prev = cur; continue;
    }
    arrays.open[i] = prev === 0 && cur !== 0 ? 1 : 0;
    arrays.close[i] = prev !== 0 && cur === 0 ? 1 : 0;
    arrays.reverse[i] = prev !== 0 && cur !== 0 && ((prev > 0) !== (cur > 0)) ? 1 : 0;
    arrays.hold[i] = cur === prev ? 1 : 0;
    arrays.change[i] = cur !== prev ? 1 : 0;
    prev = cur;
  }
  const event = params && params.event;
  if (event) {
    const key = String(event);
    if (!(key in arrays)) throw new OplibError('E_BAD_CONFIG', `STATE_TRANSITION unknown event ${event}`);
    return arrays[key];
  }
  return arrays;
}

function tradeGroupControl(positionArg, params) {
  const w = toFlatArray(positionArg, 'position');
  const groups = [];
  let cur = null;
  const close = (idx) => { if (cur) { cur.end = idx - 1; cur.bars = cur.end - cur.start + 1; cur.exitIndex = idx; groups.push(cur); cur = null; } };
  for (let i = 0; i < w.length; i++) {
    const v = w[i];
    if (!isFiniteNum(v) || v === 0) { if (!isFiniteNum(v) && cur) close(i); else close(i); continue; }
    const dir = Math.sign(v);
    if (cur && cur.direction === dir) { cur.end = i; cur.bars = cur.end - cur.start + 1; }
    else { close(i); cur = { groupId: groups.length, start: i, end: i, entryIndex: i, exitIndex: null, direction: dir, bars: 1 }; }
  }
  close(w.length);
  return groups;
}

function filterControl(valuesArg, conditionArg, params) {
  const values = toFlatArray(valuesArg, 'values');
  const cond = toFlatArray(conditionArg, 'condition');
  if (values.length !== cond.length) throw new OplibError('E_BAD_DATA', `FILTER values length ${values.length} != condition length ${cond.length}`);
  const out = [];
  for (let i = 0; i < values.length; i++) {
    if (isFiniteNum(cond[i]) && cond[i] !== 0) out.push(values[i]);
  }
  return out;
}

function seriesMaxControl(arr) {
  const v = toFlatArray(arr, 'series');
  if (!v.length || !strictFiniteArray(v, 'series')) return NaN;
  let m = -Infinity;
  for (const x of v) if (x > m) m = x;
  return numOut(m);
}
function cummaxControl(arr) {
  const v = toFlatArray(arr, 'series');
  if (!v.length || !strictFiniteArray(v, 'series')) return v.map(() => NaN);
  const out = new Array(v.length);
  let m = -Infinity;
  for (let i = 0; i < v.length; i++) { if (v[i] > m) m = v[i]; out[i] = numOut(m); }
  return out;
}

function seriesLastControl(arr) {
  const v = toFlatArray(arr, 'series');
  if (!v.length) return NaN;
  const last = v[v.length - 1];
  return isFiniteNum(last) ? numOut(last) : NaN;
}
function matrixColumnControl(matrixArg, indexArg, params) {
  const K = params.assets;
  if (!Number.isInteger(K) || K <= 0) throw new OplibError('E_BAD_CONFIG', 'matrix_column requires positive integer params.assets');
  const idx = indexArg;
  if (!Number.isInteger(idx) || idx < 0 || idx >= K) throw new OplibError('E_BAD_CONFIG', `matrix_column index ${idx} outside [0,${K - 1}]`);
  const rows = normalizeAssetReturns(matrixArg, K);
  return rows.map(row => (isFiniteNum(row[idx]) ? numOut(row[idx]) : NaN));
}

function endRegimeControl(scanObj, params) {
  if (!scanObj || typeof scanObj !== 'object') throw new OplibError('E_BAD_DATA', 'END_REGIME requires SCAN output object');
  const p = params || {};
  const navArr = Array.isArray(scanObj.nav) ? scanObj.nav.slice() : [];
  const retArr = Array.isArray(scanObj.ret) ? scanObj.ret.slice() : [];
  const posArr = Array.isArray(scanObj.position) ? scanObj.position.slice() : [];
  const costArr = Array.isArray(scanObj.cost_rate) ? scanObj.cost_rate.slice() : [];
  const turnArr = Array.isArray(scanObj.turnover) ? scanObj.turnover.slice() : [];
  const grossArr = Array.isArray(scanObj.gross) ? scanObj.gross.slice() : [];
  const N = retArr.length;
  if (!N) throw new OplibError('E_BAD_DATA', 'END_REGIME requires non-empty SCAN outputs');
  let finalNav = navArr[N - 1];
  const lastPos = posArr[N - 1];
  let finalPosition = lastPos;
  let forcedClose = null;
  const mode = p.mode || 'MARK_TO_MARKET';
  if (mode === 'FORCE_CLOSE') {
    let rate = p.feeRate;
    if (!isFiniteNum(rate)) {
      const costCfg = p.cost || { mode: 'ZERO_COST' };
      if (costCfg.mode === 'ZERO_COST') rate = 0;
      else if (costCfg.mode === 'PROPORTIONAL') rate = costCfg.rate;
      else if (costCfg.mode === 'ASYMMETRIC') rate = lastPos > 0 ? costCfg.sellRate : costCfg.buyRate;
      else rate = 0;
    }
    const exitCostRate = isFiniteNum(lastPos) && isFiniteNum(rate) ? Math.abs(lastPos) * rate : NaN;
    const prevNav = N >= 2 ? navArr[N - 2] : 1;
    const entryCost = costArr.length === N ? costArr[N - 1] : 0;
    const combinedCostRate = (isFiniteNum(entryCost) && isFiniteNum(exitCostRate))
      ? numOut(1 - (1 - entryCost) * (1 - exitCostRate)) : NaN;
    if (isFiniteNum(finalNav) && isFiniteNum(exitCostRate) && (1 - exitCostRate) > 0 && isFiniteNum(prevNav) && prevNav !== 0) {
      finalNav = numOut(finalNav * (1 - exitCostRate));
      navArr[N - 1] = finalNav;
      retArr[N - 1] = numOut(finalNav / prevNav - 1);
      if (costArr.length === N) costArr[N - 1] = combinedCostRate;
      if (turnArr.length === N) turnArr[N - 1] = isFiniteNum(turnArr[N - 1]) && isFiniteNum(lastPos) ? numOut(turnArr[N - 1] + Math.abs(lastPos)) : NaN;
      forcedClose = { closeAtEnd: true, closedPosition: lastPos, feeRate: rate, exitCostRate: numOut(exitCostRate), exitTurnover: numOut(Math.abs(lastPos)), combinedCostRate };
    } else {
      finalNav = NaN; navArr[N - 1] = NaN; retArr[N - 1] = NaN;
      if (costArr.length === N) costArr[N - 1] = NaN;
      if (turnArr.length === N) turnArr[N - 1] = NaN;
      forcedClose = { closeAtEnd: true, closedPosition: lastPos, feeRate: rate, exitCostRate: NaN, exitTurnover: NaN, combinedCostRate: NaN, invalid: true };
    }
    finalPosition = 0;
  } else if (mode !== 'MARK_TO_MARKET') throw new OplibError('E_BAD_CONFIG', `unknown end regime ${mode}`);
  return { ...scanObj, nav: navArr, ret: retArr, cost_rate: costArr, turnover: turnArr, gross: grossArr, finalNav, finalPosition, forcedClose };
}

function assembleTradingControl(endObj, transitionsObj, tradeGroups, executionObj, targetPosition) {
  if (!endObj || typeof endObj !== 'object') throw new OplibError('E_BAD_DATA', 'ASSEMBLE_TRADING requires END_REGIME object');
  const ret = endObj.ret || [];
  const N = ret.length;
  const navPath = [1, ...(endObj.nav || [])];
  let tradeCount = 0;
  if (Array.isArray(endObj.turnover)) for (const x of endObj.turnover) if (isFiniteNum(x) && x !== 0) tradeCount++;
  let groups = Array.isArray(tradeGroups) ? tradeGroups.map(g => ({ ...g })) : [];
  if (endObj.forcedClose && isFiniteNum(endObj.forcedClose.closedPosition) && endObj.forcedClose.closedPosition !== 0 && groups.length) {
    for (let i = groups.length - 1; i >= 0; i--) {
      const g = groups[i];
      if (g.end === N - 1 && Math.sign(g.direction) === Math.sign(endObj.forcedClose.closedPosition)) {
        g.exitIndex = N;
        g.forcedClose = true;
        g.exitCostRate = endObj.forcedClose.exitCostRate;
        g.exitTurnover = endObj.forcedClose.exitTurnover;
        g.bars = g.end - g.start + 1;
        break;
      }
    }
  }
  return {
    position: endObj.position,
    targetPosition: targetPosition ?? null,
    returns: ret,
    nav: navPath,
    turnover: endObj.turnover,
    costSeries: endObj.cost_rate,
    grossReturns: endObj.gross,
    finalNav: endObj.finalNav,
    finalPosition: endObj.finalPosition,
    forcedClose: endObj.forcedClose || null,
    trades: tradeCount,
    tradeGroups: groups,
    transitions: transitionsObj,
    N,
    assetReturns: executionObj && Array.isArray(executionObj.periodReturns) ? executionObj.periodReturns : null,
  };
}

function pipelineControl(args, params, ctx) {
  const names = (params && params.stepNames) || args.map((_, i) => `step${i}`);
  const localSymbols = { ...(ctx.symbols || {}) };
  let last;
  for (let i = 0; i < args.length; i++) {
    const stepCtx = { ...ctx, symbols: localSymbols };
    last = evalNode(args[i], stepCtx);
    if (names[i]) localSymbols[names[i]] = last;
  }
  return last;
}

export function evalControl(op, args, params, ctx) {
  const opName = String(op);
  const opKey = opName.toLowerCase();
  if (opKey === 'scan') return scanControl(args, params || {}, ctx);
  if (opKey === 'pipeline') return pipelineControl(args, params || {}, ctx);
  const p = params ? resolveParam(params, ctx) : {};
  switch (opKey) {
    case 'series_mean': {
      const v = args[0];
      if (!isArray(v)) return NaN;
      if (!v.length || !strictFiniteArray(v, 'series')) return NaN;
      return numOut(meanOf(v));
    }
    case 'series_sample_std': {
      const v = args[0];
      if (!isArray(v) || !v.length || !strictFiniteArray(v, 'series')) return NaN;
      return numOut(sampleStdOf(v));
    }
    case 'series_length': {
      const v = args[0];
      if (isArray(v)) return v.length;
      if (typeof v === 'number') return 1;
      throw new OplibError('E_BAD_DATA', 'series_length expects array or scalar');
    }
    case 'series_sum_abs': {
      const v = args[0];
      if (!isArray(v) || !v.length || !strictFiniteArray(v, 'series')) return NaN;
      return numOut(neumaierSum(v.map(x => Math.abs(x))));
    }
    case 'series_sum': {
      const v = args[0];
      if (!isArray(v) || !v.length || !strictFiniteArray(v, 'series')) return NaN;
      return numOut(neumaierSum(v));
    }
    case 'run_length': case 'run_lengths': return runLengthsControl(args[0], Boolean(p.includeZero));
    case 'availability': return availabilityControl(args[0], args[1], args[2]);
    case 'open_count': {
      const w = toFlatArray(args[0], 'position');
      if (!w.length) return 0;
      if (!strictFiniteArray(w, 'position')) return NaN;
      let prev = 0, count = 0;
      for (const x of w) {
        if (x !== 0 && prev === 0) count++;
        prev = x;
      }
      return count;
    }
    case 'compound_final': {
      const r = toFlatArray(args[0], 'returns');
      if (!r.length || !strictFiniteArray(r, 'returns')) return NaN;
      let v = 1;
      for (const x of r) v *= (1 + x);
      return numOut(v);
    }
    case 'compound_nav': {
      const r = toFlatArray(args[0], 'returns');
      if (!r.length || !strictFiniteArray(r, 'returns')) return NaN;
      const nav = new Array(r.length + 1); nav[0] = 1;
      let v = 1;
      for (let i = 0; i < r.length; i++) {
        v *= (1 + r[i]);
        if (!Number.isFinite(v)) return NaN;
        nav[i + 1] = numOut(v);
      }
      return nav;
    }
    case 'max_drawdown': return maxDrawdownControl(args[0]);
    case 'win_ratio': return winRatioControl(args[0], args[1], args[2], args[3]);
    case 'simple_returns': case 'price_returns': return simpleReturns(args[0]);
    case 'coalesce': {
      for (const v of args) if (v !== null && v !== undefined) return v;
      return NaN;
    }
    case 'fixed_weight_returns': return fixedWeightReturns(args[0], args[1]);
    case 'initial_portfolio_returns': return initialPortfolioReturns(args[0], args[1]);
    case 'cash_return': {
      const mode = p.mode || (args.length ? 'INTEREST_RETURN' : 'ZERO_RETURN');
      if (mode === 'ZERO_RETURN') {
        if (args.length && args[0] != null) {
          const x = args[0];
          return isArray(x) ? x.map(() => 0) : 0;
        }
        return 0;
      }
      // args: [cashReturns?] or [annualRate?, A?]; also params can carry annualRate/A.
      const cashReturns = args[0] ?? p.cashReturns;
      if (isArray(cashReturns)) return cashReturns.slice();
      const annualRate = isFiniteNum(p.annualRate) ? p.annualRate : (isFiniteNum(args[0]) ? args[0] : undefined);
      const A = isFiniteNum(p.A) ? p.A : (isFiniteNum(args[1]) ? args[1] : undefined);
      if (isFiniteNum(annualRate) && isFiniteNum(A) && A > 0) return numOut(Math.pow(1 + annualRate, 1 / A) - 1);
      throw new OplibError('E_BAD_CONFIG', 'cash_return INTEREST_RETURN requires cashReturns or annualRate and A');
    }
    case 'transaction_cost': {
      const delta = toFlatArray(args[0], 'deltaWeights');
      const mode = p.mode || 'ZERO_COST';
      const cfg = { mode, rate: p.rate, buyRate: p.buyRate, sellRate: p.sellRate };
      return delta.map(d => costRateForDelta(d, cfg));
    }
    case 'position_regime': {
      const x = args[0];
      const fn = v => clipPosition(v, p.mode || 'LONG_ONLY', p.leverage);
      if (isArray(x)) return x.map(fn);
      return fn(x);
    }
    case 'rebalance_schedule': return applyRebalance(args[0], args[1], p.mode || 'DAILY');
    case 'simulate_trading': return simulateTradingControl(args, params, ctx);
    case 'asof_align': return asofAlignControl(args[0], args[1], args[2], p);
    case 'rebalance_mask': return rebalanceMaskControl(args[0], args[1], p);
    case 'execution_align': return executionAlignControl(args, p);
    case 'field': return getFieldControl(args[0], args[1]);
    case 'state_transition': return stateTransitionControl(args[0], p);
    case 'trade_group': return tradeGroupControl(args[0], p);
    case 'filter': return filterControl(args[0], args[1], p);
    case 'series_max': return seriesMaxControl(args[0]);
    case 'cummax': return cummaxControl(args[0]);
    case 'series_last': return seriesLastControl(args[0]);
    case 'matrix_column': return matrixColumnControl(args[0], args[1], p);
    case 'end_regime': return endRegimeControl(args[0], p);
    case 'assemble_trading': return assembleTradingControl(args[0], args[1], args[2], args[3]);
    default: throw new OplibError('E_FORBIDDEN_OP', `unknown structured control node "${op}"`);
  }
}

export function evalNode(node, ctx) {
  if (!node || typeof node !== 'object') throw new OplibError('E_BAD_TREE', 'invalid AST node');
  switch (node.type) {
    case 'const': return node.value;
    case 'symbol': {
      if (!ctx.symbols || !(node.name in ctx.symbols)) throw new OplibError('E_MISSING_DATA', `symbol "${node.name}" is not bound`);
      return ctx.symbols[node.name];
    }
    case 'ref': {
      if (!ctx.shared || !(node.id in ctx.shared)) throw new OplibError('E_BAD_TREE', `shared expression ${node.id} not found`);
      if (node.id in ctx.cache) {
        if (ctx.stats) ctx.stats.cacheHits++;
        return ctx.cache[node.id];
      }
      if (ctx.stats) ctx.stats.cacheMisses++;
      ctx.cache[node.id] = evalNode(ctx.shared[node.id], ctx);
      return ctx.cache[node.id];
    }
    case 'operator': {
      if ((node.op === 'if') && node.args.length !== 3) throw new OplibError('E_ARITY', 'if expects 3 args');
      const vals = node.args.map(a => evalNode(a, ctx));
      return evalOperator(node.op, vals, ctx);
    }
    case 'call': {
      const def = resolveOperator(node.name);
      if (!def) throw new OplibError('E_UNKNOWN_FUNCTION', `unknown quant-oplib operator "${node.name}"`);
      const n = node.args.length;
      if (def.minArgs !== null && n < def.minArgs) throw new OplibError('E_ARITY', `${node.name} expects at least ${def.minArgs} args, got ${n}`);
      if (def.maxArgs !== null && n > def.maxArgs) throw new OplibError('E_ARITY', `${node.name} expects at most ${def.maxArgs} args, got ${n}`);
      const args = node.args.map(a => evalNode(a, ctx));
      return def.fn(args, { T: ctx.T, N: ctx.N, dates: ctx.dates || null });
    }
    case 'control': {
      const opn = String(node.op).toLowerCase();
      if (opn === 'pipeline') {
        // pipeline orchestrates step ASTs lazily (each step may bind symbols for later steps)
        return evalControl(node.op, node.args || [], node.params || {}, ctx);
      }
      const args = (node.args || []).map(a => evalNode(a, ctx));
      return evalControl(node.op, args, node.params || {}, ctx);
    }
    case 'slot': throw new OplibError('E_BAD_TREE', `unbound template slot "${node.name}"`);
    default: throw new OplibError('E_BAD_TREE', `unknown AST node type ${node.type}`);
  }
}

export function evaluateAst(ast, symbols, meta = {}) {
  const ctx = {
    symbols,
    shared: meta.shared || {},
    cache: meta.cache || {},
    stats: meta.stats || null,
    T: meta.T ?? null,
    N: meta.N ?? null,
    dates: meta.dates ?? null,
  };
  return evalNode(ast, ctx);
}
