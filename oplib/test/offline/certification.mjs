import { spawnSync } from 'node:child_process';
import process from 'node:process';
import { delimiter } from 'node:path';
import { fileURLToPath } from 'node:url';
import { OplibError } from '../../src/errors.mjs';

export function runCertificationRequest(request) {
  const pythonPath = fileURLToPath(new URL('../../python/', import.meta.url));
  const rootPython = fileURLToPath(new URL('../../../.venv/bin/python', import.meta.url));
  const env = {
    ...process.env,
    PYTHONPATH: [fileURLToPath(new URL('../', import.meta.url)), pythonPath, process.env.PYTHONPATH].filter(Boolean).join(delimiter),
    QUANT_OPLIB_NODE: process.execPath,
  };
  const input = typeof request === 'string' ? request : JSON.stringify(request, (_, value) => {
    if (typeof value === 'number' && !Number.isFinite(value) && !Number.isNaN(value)) {
      throw new OplibError('E_NONFINITE_INPUT', 'infinite values cannot be passed to certification');
    }
    return value;
  });
  const invoke = python => spawnSync(python, ['-m', 'offline.certification_cli'], {
    input,
    encoding: 'utf8', env, maxBuffer: 64 * 1024 * 1024, timeout: 150_000,
  });
  const configured = process.env.QUANT_OPLIB_PYTHON;
  let result = invoke(configured || rootPython);
  if (!configured && result.error?.code === 'ENOENT') result = invoke('python3');
  if (result.error || result.status !== 0) throw new OplibError('E_CERT_ENGINE', result.error?.message || result.stderr.trim());
  return JSON.parse(result.stdout);
}

export function certifiedEvaluateFormula(formula, columns, options) {
  return runCertificationRequest({ ...options, allowed_windows: options?.allowed_windows ?? options?.allowedWindows, formula, columns });
}

export function certifiedEvaluateMany(formulas, columns, options) {
  const response = runCertificationRequest({ ...options, allowed_windows: options?.allowed_windows ?? options?.allowedWindows, formulas, columns });
  return response.results ?? [response];
}

export function inspectFormulaPrecision(formula, columns, options) {
  return certifiedEvaluateFormula(formula, columns, { ...options, mode: 'precision' });
}

export function inspectManyPrecision(formulas, columns, options) {
  return certifiedEvaluateMany(formulas, columns, { ...options, mode: 'precision' });
}
