import { useCallback, useState } from "react";
import { FieldSpec, NumericRange, parseNumeric } from "./numeric";

export type FieldDefs<K extends string> = Record<K, FieldSpec>;

export interface SubmittedValues<K extends string> {
  numbers: Record<K, number>;
  /** Normalised text exactly as typed (comma -> dot, trimmed), for the "Inputs used" list. */
  texts: Record<K, string>;
}

function emptyValues<K extends string>(defs: FieldDefs<K>): Record<K, string> {
  return Object.fromEntries(Object.keys(defs).map((k) => [k, ""])) as Record<K, string>;
}

/**
 * State for a group of typed numeric fields. Values are kept as the raw strings
 * the user typed; nothing is calculated while typing. Validation runs on blur
 * and on submit, and a shown error is re-checked as the user edits so it clears
 * once the value is fixed.
 */
export function useNumericForm<K extends string>(defs: FieldDefs<K>, ranges?: Partial<Record<K, NumericRange>>) {
  const [values, setValues] = useState<Record<K, string>>(() => emptyValues(defs));
  const [errors, setErrors] = useState<Partial<Record<K, string>>>({});

  const check = useCallback(
    (key: K, raw: string) => {
      const res = parseNumeric(raw, defs[key], ranges?.[key]);
      return res.ok ? undefined : res.error;
    },
    [defs, ranges]
  );

  const setValue = useCallback(
    (key: K, raw: string) => {
      setValues((prev) => ({ ...prev, [key]: raw }));
      setErrors((prev) => (prev[key] ? { ...prev, [key]: check(key, raw) } : prev));
    },
    [check]
  );

  const blur = useCallback(
    (key: K) => setErrors((prev) => ({ ...prev, [key]: check(key, values[key]) })),
    [check, values]
  );

  const validateAll = useCallback((): SubmittedValues<K> | null => {
    const nextErrors: Partial<Record<K, string>> = {};
    const numbers = {} as Record<K, number>;
    const texts = {} as Record<K, string>;
    for (const key of Object.keys(defs) as K[]) {
      const res = parseNumeric(values[key], defs[key], ranges?.[key]);
      if (res.ok) {
        numbers[key] = res.value;
        texts[key] = res.text;
      } else {
        nextErrors[key] = res.error;
      }
    }
    setErrors(nextErrors);
    return Object.keys(nextErrors).length === 0 ? { numbers, texts } : null;
  }, [defs, ranges, values]);

  const reset = useCallback(() => {
    setValues(emptyValues(defs));
    setErrors({});
  }, [defs]);

  const fill = useCallback((next: Record<K, string>) => {
    setValues(next);
    setErrors({});
  }, []);

  return { values, errors, setValue, blur, validateAll, reset, fill };
}
