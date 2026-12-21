export class OplibError extends Error {
  constructor(code, message, detail = {}) {
    super(message);
    this.name = 'OplibError';
    this.code = code;
    this.detail = detail;
  }
}
export function err(code, message, detail) { throw new OplibError(code, message, detail); }
