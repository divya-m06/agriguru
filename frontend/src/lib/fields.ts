import type { FieldSpec } from "./numeric.ts";

/** Labels and units of the numeric inputs, shared by the forms, the results and the history. */
export const CROP_FIELDS = {
  N: { label: "Nitrogen (N)" },
  P: { label: "Phosphorus (P)" },
  K: { label: "Potassium (K)" },
  temperature: { label: "Temperature", unit: "°C" },
  humidity: { label: "Relative humidity", unit: "%" },
  ph: { label: "Soil pH" },
  rainfall: { label: "Rainfall", unit: "mm" },
} satisfies Record<string, FieldSpec>;

export const YIELD_FIELDS = {
  year: { label: "Year", integer: true },
  rainfall_mm: { label: "Average annual rainfall", unit: "mm/year" },
  pesticides_tonnes: { label: "Pesticides used (national total)", unit: "tonnes" },
  temperature_c: { label: "Average temperature", unit: "°C" },
} satisfies Record<string, FieldSpec>;

export const FERTILIZER_FIELDS = {
  temperature: { label: "Temperature", unit: "°C" },
  humidity: { label: "Relative humidity", unit: "%" },
  moisture: { label: "Soil moisture", unit: "%" },
  nitrogen: { label: "Nitrogen (N)" },
  phosphorous: { label: "Phosphorus (P)" },
  potassium: { label: "Potassium (K)" },
} satisfies Record<string, FieldSpec>;
