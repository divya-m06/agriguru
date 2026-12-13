/**
 * Parsing and validation for typed numeric model inputs.
 *
 * The value the user typed is the value that is sent: no rounding, no step
 * snapping, nothing changed on blur. A comma is accepted as the decimal
 * separator, surrounding spaces are trimmed, and an empty field is an error
 * (never 0).
 */

export interface NumericRange {
  min: number;
  max: number;
  training_min?: number;
  training_max?: number;
  unit?: string;
  integer?: boolean;
}

export interface FieldSpec {
  label: string;
  unit?: string;
  integer?: boolean;
}

export type ParseResult =
  | { ok: true; value: number; text: string }
  | { ok: false; error: string };

const DECIMAL = /^[+-]?(\d+(\.\d*)?|\.\d+)$/;
const INTEGER = /^[+-]?\d+$/;

/** Trim and turn a single decimal comma into a dot. "6,55 " -> "6.55". */
export function normalizeNumericText(raw: string): string {
  const trimmed = raw.trim();
  const commas = (trimmed.match(/,/g) || []).length;
  if (commas === 1 && !trimmed.includes(".")) return trimmed.replace(",", ".");
  return trimmed;
}

/** Format a bound for messages without trailing zeros: 3 -> "3", 11.21 -> "11.21". */
export function formatBound(x: number): string {
  if (!Number.isFinite(x)) return String(x);
  return Number.isInteger(x) ? String(x) : String(Number(x.toFixed(4)));
}

/**
 * "Training data 25 to 38 °C". Rounded outwards to 2 decimals, like the backend's warnings, so a
 * value inside the range shown never gives a warning.
 */
export function trainingRangeText(range: NumericRange, unit?: string, label = "Training data"): string | null {
  if (range.training_min === undefined || range.training_max === undefined) return null;
  const low = Math.floor(Number((range.training_min * 100).toFixed(6))) / 100;
  const high = Math.ceil(Number((range.training_max * 100).toFixed(6))) / 100;
  return `${label} ${formatBound(low)} to ${formatBound(high)}${unit ? ` ${unit}` : ""}`;
}

export function parseNumeric(raw: string, spec: FieldSpec, range?: NumericRange): ParseResult {
  const text = normalizeNumericText(raw);
  if (text === "") return { ok: false, error: `${spec.label} is required.` };

  const integer = spec.integer || range?.integer;
  if (integer) {
    if (!INTEGER.test(text)) return { ok: false, error: `${spec.label} must be a whole number (for example 2010).` };
  } else if (!DECIMAL.test(text)) {
    return { ok: false, error: `${spec.label} must be a number, for example 6.55 (a comma also works: 6,55).` };
  }

  const value = Number(text);
  if (!Number.isFinite(value)) return { ok: false, error: `${spec.label} is too large.` };

  if (range && (value < range.min || value > range.max)) {
    const unit = spec.unit ?? range.unit;
    const suffix = unit ? ` ${unit}` : "";
    return {
      ok: false,
      error: `${spec.label} must be between ${formatBound(range.min)} and ${formatBound(range.max)}${suffix}.`,
    };
  }
  return { ok: true, value, text };
}
