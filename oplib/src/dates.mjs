import { OplibError } from './errors.mjs';

function daysInMonth(year, month) {
  if (month === 2) return year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0) ? 29 : 28;
  return [4, 6, 9, 11].includes(month) ? 30 : 31;
}
function shiftMonthsISO(y, m, d, months) {
  const total = y * 12 + (m - 1) - months;
  const ny = Math.floor(total / 12);
  if (ny < 1) return null;
  const nm = total - ny * 12 + 1;
  const lastDay = daysInMonth(ny, nm);
  const nd = d === daysInMonth(y, m) ? lastDay : Math.min(d, lastDay);
  return `${String(ny).padStart(4, '0')}-${String(nm).padStart(2, '0')}-${String(nd).padStart(2, '0')}`;
}
export function calendarLagIndices(dates, months) {
  if (!Array.isArray(dates) || dates.length === 0) throw new OplibError('E_NEED_DATES', 'calendar operator requires ctx.dates');
  return dates.map((current, i) => {
    if (typeof current !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(current)) {
      throw new OplibError('E_BAD_DATA', `dates[${i}] must use YYYY-MM-DD`);
    }
    const [y, m, d] = current.split('-').map(Number);
    if (y < 1 || m < 1 || m > 12 || d < 1 || d > daysInMonth(y, m) || (i > 0 && dates[i - 1] >= current)) {
      throw new OplibError('E_BAD_DATA', `dates[${i}] must be a valid date in strictly increasing order`);
    }
    const target = shiftMonthsISO(y, m, d, months);
    return target === null ? -1 : findLastIndexLE(dates, target, i);
  });
}
function findLastIndexLE(dates, target, before) {
  let lo = 0, hi = before - 1, ans = -1;
  while (lo <= hi) {
    const mid = lo + Math.floor((hi - lo) / 2);
    if (dates[mid] <= target) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

const ISO_TIMESTAMP = /^(\d{4})-(\d{2})-(\d{2})(?:[Tt ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?([Zz]|[+-]\d{2}:\d{2})?)?$/;

export function parseTimestamp(value) {
  if (value instanceof Date && Number.isFinite(value.getTime())) value = value.toISOString();
  const match = typeof value === 'string' && ISO_TIMESTAMP.exec(value);
  if (!match) throw new OplibError('E_BAD_TIME', 'expected an ISO date or timestamp');
  const [, y, m, d, h = '00', min = '00', sec = '00', fraction = '', zone = 'Z'] = match;
  const month = Number(m), day = Number(d), year = Number(y);
  if (!year || month < 1 || month > 12 || day < 1 || day > daysInMonth(year, month)
    || Number(h) > 23 || Number(min) > 59 || Number(sec) > 59) {
    throw new OplibError('E_BAD_TIME', 'invalid calendar date or clock time');
  }
  const base = Date.parse(`${y}-${m}-${d}T${h}:${min}:${sec}${zone.toUpperCase()}`);
  if (!Number.isFinite(base)) throw new OplibError('E_BAD_TIME', 'invalid UTC offset');
  return BigInt(base) * 1_000_000n + BigInt(fraction.padEnd(9, '0'));
}

export function formatTimestamp(stamp) {
  const remainder = ((stamp % 1_000_000_000n) + 1_000_000_000n) % 1_000_000_000n;
  const base = new Date(Number((stamp - remainder) / 1_000_000n)).toISOString();
  const digits = String(remainder).padStart(9, '0').replace(/0+$/, '');
  return base.slice(0, -5) + (digits ? `.${digits}` : '') + '+00:00';
}

export function normalizeDates(axis, length) {
  if (!Array.isArray(axis) || axis.length !== length) {
    throw new OplibError('E_BAD_DATA', 'observation dates must match the time axis');
  }
  const dates = axis.map(date => formatTimestamp(parseTimestamp(date)).split('T')[0]);
  if (dates.some((date, i) => i && dates[i-1] >= date)) {
    throw new OplibError('E_BAD_DATA', 'observation dates must be strictly increasing in UTC');
  }
  return dates;
}
