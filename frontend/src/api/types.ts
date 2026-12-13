export interface ApiError {
  error: {
    code: string;
    message: string;
    details: unknown[];
  };
}

export interface ModelHealthStatus {
  loaded: boolean;
  version: string;
  run_mode: string;
  error?: string | null;
  load_seconds?: number | null;
  details: Record<string, unknown>;
}

export type ModelKey =
  | "crop_recommendation"
  | "fertilizer_recommendation"
  | "yield_prediction"
  | "disease_detection";

export interface HealthResponse {
  status: string;
  app: string;
  models: Record<string, ModelHealthStatus>;
}

export interface ModelDetailItem {
  key: string;
  name: string;
  version: string;
  run_mode: string;
  loaded: boolean;
  training_date?: string | null;
  headline_metrics: Record<string, unknown>;
  input_schema: Record<string, unknown>;
  limitations: string;
}

export interface ModelsListResponse {
  models: ModelDetailItem[];
}

export interface RangeBounds {
  min: number;
  max: number;
  mean?: number;
  std?: number;
}

/** min/max: physical limits that are enforced. training_min/max: what the model was trained on. */
export interface AllowedRange {
  min: number;
  max: number;
  training_min: number;
  training_max: number;
  unit: string;
  label: string;
  integer: boolean;
}

export interface MetaOptionsResponse {
  crop_recommendation: {
    allowed_ranges: Partial<Record<keyof CropPredictRequest, AllowedRange>>;
    input_ranges: Record<string, RangeBounds>;
    classes: string[];
  };
  yield_prediction: {
    crops: string[];
    areas: string[];
    allowed_ranges: Partial<Record<"year" | "rainfall_mm" | "pesticides_tonnes" | "temperature_c", AllowedRange>>;
    input_ranges: Record<string, RangeBounds>;
    year_range: { min: number; max: number; training_min: number; training_max: number };
  };
  fertilizer_recommendation: {
    soil_types: string[];
    crop_types: string[];
    classes: string[];
    allowed_ranges: Partial<Record<"temperature" | "humidity" | "moisture" | "nitrogen" | "potassium" | "phosphorous", AllowedRange>>;
    numeric_ranges: Record<string, RangeBounds>;
  };
  disease_detection: {
    max_upload_mb: number;
    accepted_formats: string[];
    num_classes: number;
  };
  crop_names: Record<string, string>;
}

export interface CropPredictRequest {
  N: number;
  P: number;
  K: number;
  temperature: number;
  humidity: number;
  ph: number;
  rainfall: number;
}

export interface CropRecommendationItem {
  crop: string;
  display_name: string;
  probability: number;
  percentage: string;
}

export interface CropPredictResponse {
  top_crop: string;
  top_crop_display_name: string;
  top_probability: number;
  recommendations: CropRecommendationItem[];
  warnings: string[];
  inputs: Record<string, number>;
}

export interface YieldPredictRequest {
  crop: string;
  year: number;
  rainfall_mm: number;
  pesticides_tonnes: number;
  temperature_c: number;
  area?: string | null;
}

export interface YieldPredictResponse {
  crop: string;
  year: number;
  area: string | null;
  yield_t_ha: number;
  yield_hg_ha: number;
  prediction_interval_80_t_ha: [number, number] | null;
  prediction_interval_80_hg_ha: [number, number] | null;
  variant_used: "with_country" | "no_country";
  variant_label: string;
  warnings: string[];
  inputs: Record<string, unknown>;
  note: string;
}

export interface FertilizerPredictRequest {
  temperature: number;
  humidity: number;
  moisture: number;
  soil_type: string;
  crop_type: string;
  nitrogen: number;
  potassium: number;
  phosphorous: number;
}

export interface FertilizerRecommendationItem {
  fertilizer: string;
  probability: number;
  confidence_pct: string;
}

export interface FertilizerPredictResponse {
  top_fertilizer: string;
  top_confidence: number;
  recommendations: FertilizerRecommendationItem[];
  warnings: string[];
  inputs: Record<string, unknown>;
  note: string;
}

export interface DiseasePredictionItem {
  class_index: number;
  class_label: string;
  crop_name: string;
  disease_name: string;
  confidence: number;
  percentage: string;
}

interface DiseaseResponseBase {
  uncertain: boolean;
  uncertainty_threshold: number;
  calibrated: boolean;
  top_predictions: DiseasePredictionItem[];
  gradcam_base64: string | null;
  note: string;
}

/** A suggestion; with status "uncertain" it must be shown as a guess. */
export interface DiseaseResult extends DiseaseResponseBase {
  status: "ok" | "uncertain";
  reason: string | null;
  message: string | null;
  predicted_crop: string;
  predicted_disease: string;
  predicted_class: string;
  confidence: number;
}

/** The photo is unusable or does not look like a leaf: there is no suggestion. */
export interface DiseaseRejection extends DiseaseResponseBase {
  status: "rejected";
  reason: string;
  message: string;
  predicted_crop: null;
  predicted_disease: null;
  predicted_class: null;
  confidence: null;
}

export type DiseasePredictResponse = DiseaseResult | DiseaseRejection;

export interface HistoryItem {
  id: number;
  created_at: string;
  model: string;
  input: Record<string, unknown>;
  output: Record<string, unknown>;
  model_version: string;
}

export interface HistoryListResponse {
  items: HistoryItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface HistoryDeleteResponse {
  success: boolean;
  id: number;
  message: string;
}
