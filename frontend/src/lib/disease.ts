import type { DiseaseResult } from "../api/types";
import { capitalise, formatPercent } from "./format.ts";

/** Readable names for dataset labels that are doubled, misspelled or oddly capitalised. */
const CROPS: Record<string, string> = { "Pepper, bell": "Bell pepper", "Cherry (including sour)": "Cherry" };
const DISEASES: Record<string, string> = {
  "Cercospora leaf spot Gray leaf spot": "Cercospora leaf spot (gray leaf spot)",
  "Spider mites Two-spotted spider mite": "Two-spotted spider mites",
  "Haunglongbing (Citrus greening)": "Huanglongbing (citrus greening)",
  "Northern Leaf Blight": "Northern leaf blight",
  "Esca (Black Measles)": "Esca (black measles)",
  "Leaf blight (Isariopsis Leaf Spot)": "Leaf blight (Isariopsis leaf spot)",
  "Leaf Mold": "Leaf mold",
  "Target Spot": "Target spot",
  "Tomato Yellow Leaf Curl Virus": "Yellow leaf curl virus",
  "Tomato mosaic virus": "Mosaic virus",
};

/** "Tomato", "Late blight" -> "Tomato, Late blight" */
export function leafName(crop: string, disease: string): string {
  return `${CROPS[crop] ?? capitalise(crop)}, ${DISEASES[disease] ?? capitalise(disease)}`;
}

export const resultName = (result: DiseaseResult): string => leafName(result.predicted_crop, result.predicted_disease);

export function diseaseCopyText(result: DiseaseResult): string {
  const low = result.status === "uncertain" ? ", low confidence" : "";
  return `Disease detection: ${resultName(result)} (${formatPercent(result.confidence)}${low})`;
}
