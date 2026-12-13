import type { YieldPredictResponse } from "../api/types";

export const capitalise = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

export const formatPercent = (fraction: number): string => `${(fraction * 100).toFixed(1)}%`;

export const formatYield = (tonnesPerHectare: number): string => `${tonnesPerHectare.toFixed(2)} t/ha`;

export function formatFileSize(bytes: number): string {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** "image/jpeg" -> "JPEG" */
export const formatImageType = (mime: string): string => mime.replace(/^image\//, "").toUpperCase();

/** The disease model has no version number, only the commit it was trained from ("git-79a794b"). */
export const formatVersion = (version: string): string =>
  version.startsWith("git-") ? `build ${version.slice(4)}` : `version ${version}`;

export const variantText = (variant: YieldPredictResponse["variant_used"]): string =>
  variant === "with_country" ? "Model with country data" : "Model without a country";

const ALGORITHMS: Record<string, string> = { GaussianNB: "Gaussian Naive Bayes", RandomForest: "Random forest" };

/** The API names a model "Crop Recommendation (GaussianNB)"; the part in brackets is the algorithm. */
export function algorithmName(modelName: string): string {
  const inner = modelName.match(/\(([^)]+)\)$/)?.[1];
  return inner ? (ALGORITHMS[inner] ?? inner) : "Not recorded";
}

const METRICS: Array<[key: string, label: string, format: (x: number) => string]> = [
  ["accuracy", "Accuracy", formatPercent],
  ["nested_accuracy_mean", "Accuracy (cross-validation)", formatPercent],
  ["macro_f1", "Macro F1", formatPercent],
  ["nested_macro_f1_mean", "Macro F1 (cross-validation)", formatPercent],
  ["top_3_accuracy", "Top-3 accuracy", formatPercent],
  ["nested_top_3_accuracy_mean", "Top-3 accuracy (cross-validation)", formatPercent],
  ["r2", "R²", (x) => x.toFixed(2)],
  ["mae_t_ha", "Mean absolute error", formatYield],
  ["rmse_t_ha", "Root mean squared error", formatYield],
];

/** The metrics a reader can use, in a fixed order. Spreads, timings and duplicate units are left out. */
export function readableMetrics(metrics: Record<string, unknown>): Array<{ label: string; value: string }> {
  return METRICS.flatMap(([key, label, format]) => {
    const value = metrics[key];
    return typeof value === "number" && Number.isFinite(value) ? [{ label, value: format(value) }] : [];
  });
}
