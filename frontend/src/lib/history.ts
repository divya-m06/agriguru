import type { HistoryItem, YieldPredictResponse } from "../api/types";
import { leafName } from "./disease.ts";
import { CROP_FIELDS, FERTILIZER_FIELDS, YIELD_FIELDS } from "./fields.ts";
import { formatFileSize, formatPercent, formatYield, variantText } from "./format.ts";
import type { FieldSpec } from "./numeric.ts";

type Names = Record<string, string>;
export interface DetailRow {
  label: string;
  value: string;
}

/** The stored JSON is read defensively: rows written by an older version may miss a field. */
const text = (value: unknown): string => (value === null || value === undefined ? "" : String(value));
const list = (value: unknown): Array<Record<string, unknown>> => (Array.isArray(value) ? value : []);

function fieldRows(fields: Record<string, FieldSpec>, input: Record<string, unknown>): DetailRow[] {
  return Object.entries(fields).flatMap(([key, spec]) =>
    text(input[key]) ? [{ label: spec.label, value: `${text(input[key])}${spec.unit ? ` ${spec.unit}` : ""}` }] : []
  );
}

/** Main result in a few words, for lists. */
export function resultSummary({ model, output }: HistoryItem): string {
  switch (model) {
    case "crop_recommendation":
      return text(output.top_crop_display_name) || "No result";
    case "yield_prediction":
      return typeof output.yield_t_ha === "number" ? formatYield(output.yield_t_ha) : "No result";
    case "fertilizer_recommendation":
      return text(output.top_fertilizer) || "No result";
    case "disease_detection":
      if (!output.predicted_disease) return "No result";
      return leafName(text(output.predicted_crop), text(output.predicted_disease)) + (output.uncertain ? " (low confidence)" : "");
    default:
      return "No result";
  }
}

/** What the prediction was made for, in a few words. */
export function inputSummary({ model, input }: HistoryItem, names: Names): string {
  const name = (value: unknown) => names[text(value)] ?? text(value);
  switch (model) {
    case "crop_recommendation":
      return fieldRows(CROP_FIELDS, input).length === 0
        ? ""
        : `N ${text(input.N)}, P ${text(input.P)}, K ${text(input.K)}, rainfall ${text(input.rainfall)} mm`;
    case "yield_prediction":
      return [name(input.crop), text(input.area), text(input.year)].filter(Boolean).join(", ");
    case "fertilizer_recommendation":
      return [name(input.crop_type), input.soil_type ? `on ${text(input.soil_type).toLowerCase()} soil` : ""].filter(Boolean).join(" ");
    case "disease_detection":
      return text(input.filename) || "Leaf photo";
    default:
      return "";
  }
}

export function inputRows({ model, input }: HistoryItem, names: Names): DetailRow[] {
  const name = (value: unknown) => names[text(value)] ?? text(value);
  switch (model) {
    case "crop_recommendation":
      return fieldRows(CROP_FIELDS, input);
    case "yield_prediction":
      return [
        { label: "Crop", value: name(input.crop) },
        { label: "Country", value: text(input.area) || "Not selected" },
        ...fieldRows(YIELD_FIELDS, input),
      ];
    case "fertilizer_recommendation":
      return [
        { label: "Soil type", value: text(input.soil_type) },
        { label: "Crop type", value: name(input.crop_type) },
        ...fieldRows(FERTILIZER_FIELDS, input),
      ];
    case "disease_detection":
      return [
        { label: "Photo", value: text(input.filename) || "Leaf photo" },
        ...(typeof input.size_bytes === "number" ? [{ label: "File size", value: formatFileSize(input.size_bytes) }] : []),
      ];
    default:
      return [];
  }
}

export function resultRows({ model, output }: HistoryItem): DetailRow[] {
  const share = (value: unknown) => (typeof value === "number" ? formatPercent(value) : "");
  switch (model) {
    case "crop_recommendation":
      return list(output.recommendations).map((r) => ({ label: text(r.display_name), value: share(r.probability) }));
    case "fertilizer_recommendation":
      return list(output.recommendations).map((r) => ({ label: text(r.fertilizer), value: share(r.probability) }));
    case "disease_detection":
      return list(output.top_predictions).map((r) => ({
        label: leafName(text(r.crop_name), text(r.disease_name)),
        value: share(r.confidence),
      }));
    case "yield_prediction": {
      const range = output.prediction_interval_80_t_ha as YieldPredictResponse["prediction_interval_80_t_ha"] | undefined;
      return [
        { label: "Yield forecast", value: resultSummary({ model, output } as HistoryItem) },
        ...(range ? [{ label: "Likely range", value: `${range[0].toFixed(2)} to ${formatYield(range[1])}` }] : []),
        ...(output.variant_used
          ? [{ label: "Model used", value: variantText(output.variant_used as YieldPredictResponse["variant_used"]) }]
          : []),
      ];
    }
    default:
      return [];
  }
}

export const savedWarnings = ({ output }: HistoryItem): string[] =>
  Array.isArray(output.warnings) ? output.warnings.map(String) : [];
