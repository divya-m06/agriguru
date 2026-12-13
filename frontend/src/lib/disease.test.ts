// Run with: npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import type { DiseaseResult } from "../api/types.ts";
import { diseaseCopyText, leafName } from "./disease.ts";

const ok: DiseaseResult = {
  status: "ok",
  reason: null,
  message: null,
  predicted_crop: "Tomato",
  predicted_disease: "Late blight",
  predicted_class: "Tomato___Late_blight",
  confidence: 0.982,
  uncertain: false,
  uncertainty_threshold: 0.65,
  calibrated: false,
  top_predictions: [],
  gradcam_base64: null,
  note: "",
};

test("names are readable", () => {
  assert.equal(leafName("Tomato", "Late blight"), "Tomato, Late blight");
  assert.equal(leafName("Pepper, bell", "healthy"), "Bell pepper, Healthy");
  assert.equal(leafName("Tomato", "Spider mites Two-spotted spider mite"), "Tomato, Two-spotted spider mites");
});

test("uncertain results keep the name and say the confidence is low", () => {
  const low: DiseaseResult = { ...ok, status: "uncertain", uncertain: true, confidence: 0.41, reason: "low_confidence" };
  assert.equal(diseaseCopyText(ok), "Disease detection: Tomato, Late blight (98.2%)");
  assert.equal(diseaseCopyText(low), "Disease detection: Tomato, Late blight (41.0%, low confidence)");
});
