import type { DiseasePredictResponse } from "../api/types";

/** Tips shown when a photo could not be used, or the model is not sure. */
export const PHOTO_TIPS = [
  "Photograph one leaf, not the whole plant.",
  "Use even daylight, without flash or hard shadows.",
  "Let the leaf fill most of the frame, in focus.",
  "Put it on a plain background, such as a sheet of paper.",
];

export interface DiseaseNotice {
  title: string;
  message: string;
  tips: string[];
}

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

/** Box above the result; null for a normal result. */
export function diseaseNotice(result: DiseasePredictResponse): DiseaseNotice | null {
  if (result.status === "rejected") {
    const notALeaf = result.reason === "not_leaf_like";
    return {
      title: notALeaf ? "This doesn't look like a plant leaf" : "This photo can't be used",
      message: notALeaf ? "No disease was suggested. If it is a leaf, try a new photo:" : result.message,
      tips: PHOTO_TIPS,
    };
  }
  if (result.status === "ok") return null;
  const lowConfidence = `The model's confidence (${percent(result.confidence)}) is below ${Math.round(result.uncertainty_threshold * 100)}%.`;
  return {
    title: "Not sure",
    message: `${result.reason === "low_confidence" ? lowConfidence : result.message} Treat the suggestion below as a guess, and try another photo or ask an expert.`,
    tips: PHOTO_TIPS,
  };
}

export function diseaseToast(result: DiseasePredictResponse): string {
  if (result.status === "rejected") return "Photo checked: no result";
  return result.status === "uncertain" ? "Analysis finished: not sure" : `Analysis finished: ${result.predicted_disease}`;
}

export function diseaseCopyText(result: DiseasePredictResponse): string {
  if (result.status === "rejected") return `Disease detection: no result. ${result.message}`;
  const name = `${result.predicted_crop} — ${result.predicted_disease}`;
  return result.status === "uncertain"
    ? `Disease detection: not sure (${percent(result.confidence)}), possibly ${name}`
    : `Disease detection: ${name} (${percent(result.confidence)})`;
}
