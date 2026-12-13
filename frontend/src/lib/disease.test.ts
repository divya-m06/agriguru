// Run with: npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import type { DiseasePredictResponse, DiseaseResult } from "../api/types.ts";
import { diseaseCopyText, diseaseNotice, diseaseToast, PHOTO_TIPS } from "./disease.ts";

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
const rejected = (reason: string, message: string): DiseasePredictResponse => ({
  ...ok,
  status: "rejected",
  reason,
  message,
  predicted_crop: null,
  predicted_disease: null,
  predicted_class: null,
  confidence: null,
});

test("ok: names the disease and shows no notice", () => {
  assert.equal(diseaseNotice(ok), null);
  assert.equal(diseaseToast(ok), "Analysis finished: Late blight");
  assert.equal(diseaseCopyText(ok), "Disease detection: Tomato — Late blight (98.2%)");
});

test("uncertain: says it is not sure and why", () => {
  const low: DiseaseResult = { ...ok, status: "uncertain", uncertain: true, confidence: 0.41, reason: "low_confidence", message: "m" };
  const notice = diseaseNotice(low);
  assert.equal(notice?.title, "Not sure");
  assert.match(notice!.message, /41\.0%\) is below 65%/);
  assert.match(diseaseCopyText(low), /not sure \(41\.0%\), possibly/);
  assert.equal(diseaseToast(low), "Analysis finished: not sure");

  // High confidence can still be uncertain: the reason must not claim the confidence is low.
  const unfamiliar: DiseaseResult = { ...low, confidence: 0.98, reason: "unfamiliar_image", message: "This photo looks different." };
  assert.match(diseaseNotice(unfamiliar)!.message, /^This photo looks different\./);
});

test("rejected: no disease name anywhere, with tips", () => {
  const notALeaf = rejected("not_leaf_like", "No leaf.");
  assert.equal(diseaseNotice(notALeaf)?.title, "This doesn't look like a plant leaf");
  assert.deepEqual(diseaseNotice(notALeaf)?.tips, PHOTO_TIPS);
  assert.equal(diseaseToast(notALeaf), "Photo checked: no result");
  assert.doesNotMatch(diseaseCopyText(notALeaf), /null|undefined|—/);

  const blurry = rejected("image_too_blurry", "This photo is too blurry.");
  assert.equal(diseaseNotice(blurry)?.title, "This photo can't be used");
  assert.equal(diseaseNotice(blurry)?.message, "This photo is too blurry.");
});
