// Run with: npm test   (Node's built-in test runner; Node >= 22.18 runs .ts directly)
import { test } from "node:test";
import assert from "node:assert/strict";
import { normalizeNumericText, parseNumeric, trainingRangeText } from "./numeric.ts";

const PH = { label: "pH" };
const PH_RANGE = { min: 3, max: 10 };

test("keeps the exact typed decimals", () => {
  assert.deepEqual(parseNumeric("6.55", PH, PH_RANGE), { ok: true, value: 6.55, text: "6.55" });
  const r = parseNumeric("202.9355362", { label: "Rainfall" });
  assert.equal(r.ok && r.value, 202.9355362);
  assert.equal(r.ok && JSON.stringify(r.value), "202.9355362");
});

test("accepts a comma as decimal separator and trims spaces", () => {
  assert.equal(normalizeNumericText("  6,55 "), "6.55");
  const r = parseNumeric(" 6,55 ", PH, PH_RANGE);
  assert.ok(r.ok);
  assert.equal(r.ok && r.value, 6.55);
});

test("empty is an error, never zero", () => {
  assert.deepEqual(parseNumeric("", PH, PH_RANGE), { ok: false, error: "pH is required." });
  assert.equal(parseNumeric("   ", PH, PH_RANGE).ok, false);
});

test("out of range gives a specific message", () => {
  assert.deepEqual(parseNumeric("15", PH, PH_RANGE), { ok: false, error: "pH must be between 3 and 10." });
  const r = parseNumeric("-1", { label: "Rainfall", unit: "mm" }, { min: 0, max: 300.5 });
  assert.deepEqual(r, { ok: false, error: "Rainfall must be between 0 and 300.5 mm." });
});

test("bounds are inclusive", () => {
  assert.ok(parseNumeric("3", PH, PH_RANGE).ok);
  assert.ok(parseNumeric("10", PH, PH_RANGE).ok);
});

test("rejects text, ambiguous separators and infinity", () => {
  for (const bad of ["abc", "6.5.5", "1,234.5", "1,2,3", "1e3", "NaN", "Infinity", "--5"]) {
    assert.equal(parseNumeric(bad, PH).ok, false, bad);
  }
  assert.equal(parseNumeric("9".repeat(400), PH).ok, false);
});

test("year must be a whole number", () => {
  const YEAR = { label: "Year", integer: true };
  assert.ok(parseNumeric("2010", YEAR).ok);
  assert.equal(parseNumeric("2010.5", YEAR).ok, false);
  assert.equal(parseNumeric("2010,0", YEAR).ok, false);
});

test("helper text shows the training range with its unit", () => {
  const range = { min: -90, max: 60, training_min: 25, training_max: 38 };
  assert.equal(trainingRangeText(range, "°C"), "Training data 25 to 38 °C");
  assert.equal(trainingRangeText({ ...range, training_min: 8.825674745, training_max: 43.67549305 }), "Training data 8.82 to 43.68");
  assert.equal(trainingRangeText({ min: 0, max: 1 }), null);
});

test("outside the training range is allowed, impossible is not", () => {
  const humidity = { min: 0, max: 100, training_min: 50, training_max: 72 };
  assert.ok(parseNumeric("95", { label: "Humidity" }, humidity).ok);
  assert.equal(parseNumeric("100,5", { label: "Humidity" }, humidity).ok, false);
});
