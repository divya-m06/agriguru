// Run with: npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import { algorithmName, formatFileSize, formatPercent, formatVersion, formatYield, readableMetrics } from "./format.ts";
import { inputRows, inputSummary, resultRows, resultSummary, savedWarnings } from "./history.ts";

const row = (model: string, input: Record<string, unknown>, output: Record<string, unknown>) => ({
  id: 1, created_at: "2026-12-13T10:00:00+00:00", model, input, output, model_version: "1.0.0",
});

test("numbers and names are rounded and readable", () => {
  assert.equal(formatPercent(0.99697), "99.7%");
  assert.equal(formatYield(2.2389), "2.24 t/ha");
  assert.equal(formatFileSize(94334), "92 KB");
  assert.equal(formatVersion("git-79a794b"), "build 79a794b");
  assert.equal(algorithmName("Crop Recommendation (GaussianNB)"), "Gaussian Naive Bayes");
  assert.equal(algorithmName("Crop Recommendation"), "Not recorded");
});

test("metrics: readable labels only, no timings, spreads or hg/ha", () => {
  const shown = readableMetrics({ nested_accuracy_mean: 0.98, elapsed_seconds: 183.95, mae_hg_ha: 16694.7, mae_t_ha: 1.6694 });
  assert.deepEqual(shown, [
    { label: "Accuracy (cross-validation)", value: "98.0%" },
    { label: "Mean absolute error", value: "1.67 t/ha" },
  ]);
});

test("history rows show names and units, not JSON", () => {
  const names = { "Rice, paddy": "Rice (paddy)" };
  const item = row(
    "yield_prediction",
    { crop: "Rice, paddy", year: 2010, rainfall_mm: 1083, pesticides_tonnes: 0, temperature_c: 26.51, area: null },
    { yield_t_ha: 3.1234, prediction_interval_80_t_ha: [2, 4.456], variant_used: "no_country" }
  );
  assert.equal(resultSummary(item), "3.12 t/ha");
  assert.equal(inputSummary(item, names), "Rice (paddy), 2010");
  assert.ok(inputRows(item, names).some((r) => r.label.startsWith("Pesticides") && r.value === "0 tonnes"));
  assert.ok(resultRows(item).some((r) => r.value === "2.00 to 4.46 t/ha"));
});

test("rows with missing fields never show undefined or null", () => {
  for (const model of ["crop_recommendation", "yield_prediction", "fertilizer_recommendation", "disease_detection"]) {
    const item = row(model, {}, {});
    const all = JSON.stringify([resultSummary(item), inputSummary(item, {}), inputRows(item, {}), resultRows(item), savedWarnings(item)]);
    assert.doesNotMatch(all, /undefined|null|NaN/, model);
  }
});
