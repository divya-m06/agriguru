import {
  ApiError,
  HealthResponse,
  ModelsListResponse,
  MetaOptionsResponse,
  CropPredictRequest,
  CropPredictResponse,
  YieldPredictRequest,
  YieldPredictResponse,
  FertilizerPredictRequest,
  FertilizerPredictResponse,
  DiseasePredictResponse,
  HistoryListResponse,
  HistoryDeleteResponse,
} from "./types";

const API_BASE_URL = import.meta.env.VITE_API_URL || "/api/v1";

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  let response: Response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    throw {
      error: {
        code: "network_error",
        message: `Cannot connect to backend server at ${API_BASE_URL}. Ensure uvicorn is running: python -m uvicorn app.main:app --reload --port 8000`,
        details: [String(err)],
      },
    } as ApiError;
  }

  if (!response.ok) {
    let errJson: ApiError;
    try {
      errJson = await response.json();
    } catch {
      errJson = {
        error: {
          code: `http_${response.status}`,
          message: `Request failed with status ${response.status} (${response.statusText}).`,
          details: [],
        },
      };
    }
    throw errJson;
  }

  return response.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>("/health"),

  getModels: () => request<ModelsListResponse>("/models"),

  getMetaOptions: () => request<MetaOptionsResponse>("/meta/options"),

  predictCrop: (payload: CropPredictRequest) =>
    request<CropPredictResponse>("/predict/crop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  predictYield: (payload: YieldPredictRequest) =>
    request<YieldPredictResponse>("/predict/yield", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  predictFertilizer: (payload: FertilizerPredictRequest) =>
    request<FertilizerPredictResponse>("/predict/fertilizer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  predictDisease: (file: File, gradcam: boolean = true) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<DiseasePredictResponse>(`/predict/disease?gradcam=${gradcam}`, {
      method: "POST",
      body: formData,
    });
  },

  getHistory: (modelOrLimit?: string | number, limit: number = 20, offset: number = 0) => {
    let model: string | undefined;
    let actualLimit = limit;
    let actualOffset = offset;
    if (typeof modelOrLimit === "number") {
      actualLimit = modelOrLimit;
      actualOffset = typeof limit === "number" && limit !== 20 ? limit : 0;
      model = undefined;
    } else {
      model = modelOrLimit;
    }
    const params = new URLSearchParams();
    if (model) params.set("model", model);
    params.set("limit", actualLimit.toString());
    params.set("offset", actualOffset.toString());
    return request<HistoryListResponse>(`/history?${params.toString()}`);
  },

  deleteHistory: (id: number) =>
    request<HistoryDeleteResponse>(`/history/${id}`, {
      method: "DELETE",
    }),
};
