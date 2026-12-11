export interface ApiError {
  error: {
    code: string;
    message: string;
    details: string[];
  };
}

export interface ModelHealthStatus {
  loaded: boolean;
  version: string;
  run_mode: string;
  error?: string | null;
}

export interface HealthResponse {
  status: string;
  app: string;
  models: Record<string, ModelHealthStatus>;
}

export interface ModelDetailItem {
  key: string;
  name: string;
  version: string;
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

export interface MetaOptionsResponse {
  crop_recommendation: {
    input_ranges: Record<string, RangeBounds>;
    classes: string[];
  };
  yield_prediction: {
    crops: string[];
    areas: string[];
    input_ranges: Record<string, RangeBounds>;
    year_range: { min: number; max: number; training_max: number };
  };
  fertilizer_recommendation: {
    soil_types: string[];
    crop_types: string[];
    numeric_ranges: Record<string, RangeBounds>;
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
  probability: number;
  percentage: string;
}

export interface CropPredictResponse {
  top_crop: string;
  top_probability: number;
  recommendations: CropRecommendationItem[];
}

export interface YieldPredictRequest {
  crop: string;
  year: number;
  rainfall_mm: number;
  pesticides_tonnes: number;
  temperature_c: number;
  area?: string;
}

export interface YieldPredictResponse {
  crop: string;
  year: number;
  yield_hg_ha: number;
  yield_t_ha: number;
  prediction_interval_80_hg_ha?: [number, number] | null;
  prediction_interval_80_t_ha?: [number, number] | null;
  variant_used: string;
  warnings: string[];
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

export interface DiseasePredictResponse {
  predicted_crop: string;
  predicted_disease: string;
  predicted_class: string;
  confidence: number;
  uncertain: boolean;
  top_predictions: DiseasePredictionItem[];
  gradcam_base64?: string | null;
  note: string;
}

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
