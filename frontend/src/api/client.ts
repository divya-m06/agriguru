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
  ModelKey,
} from "./types";

/** Defaults to the Vite dev proxy (/api -> http://127.0.0.1:8000). Set VITE_API_URL to call the API directly. */
export const API_BASE_URL: string = import.meta.env.VITE_API_URL || "/api/v1";

const TIMEOUT_MS = 60_000;

function apiError(code: string, message: string, details: unknown[] = []): ApiError {
  return { error: { code, message, details } };
}

const UNREACHABLE = apiError(
  "backend_unreachable",
  "Cannot reach the backend API. Start it with: .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --app-dir backend --port 8000"
);

export function isApiError(value: unknown): value is ApiError {
  const err = (value as ApiError | null)?.error;
  return typeof err?.code === "string" && typeof err?.message === "string";
}

/** Human-readable message for anything a query or mutation can throw. */
export function errorMessage(value: unknown): string {
  if (isApiError(value)) return value.error.message;
  if (value instanceof Error) return value.message;
  return "An unexpected error occurred.";
}

async function request<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${endpoint}`, { ...options, signal: controller.signal });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") {
      throw apiError("timeout", `The server did not answer within ${TIMEOUT_MS / 1000} seconds.`);
    }
    throw UNREACHABLE;
  } finally {
    clearTimeout(timer);
  }

  if (response.ok) return (await response.json()) as T;

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (isApiError(body)) throw body;
  // The Vite proxy answers 5xx without a JSON body when the backend is down.
  if (response.status >= 500) throw UNREACHABLE;
  throw apiError(`http_${response.status}`, `Request failed with status ${response.status}.`);
}

function postJson<T>(endpoint: string, payload: unknown): Promise<T> {
  return request<T>(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export const api = {
  getHealth: () => request<HealthResponse>("/health"),
  getModels: () => request<ModelsListResponse>("/models"),
  getMetaOptions: () => request<MetaOptionsResponse>("/meta/options"),

  predictCrop: (payload: CropPredictRequest) => postJson<CropPredictResponse>("/predict/crop", payload),
  predictYield: (payload: YieldPredictRequest) => postJson<YieldPredictResponse>("/predict/yield", payload),
  predictFertilizer: (payload: FertilizerPredictRequest) =>
    postJson<FertilizerPredictResponse>("/predict/fertilizer", payload),

  predictDisease: (file: File, gradcam = true) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<DiseasePredictResponse>(`/predict/disease?gradcam=${gradcam}`, {
      method: "POST",
      body: formData,
    });
  },

  getHistory: (params: { model?: ModelKey; limit?: number; offset?: number } = {}) => {
    const query = new URLSearchParams();
    if (params.model) query.set("model", params.model);
    query.set("limit", String(params.limit ?? 20));
    query.set("offset", String(params.offset ?? 0));
    return request<HistoryListResponse>(`/history?${query.toString()}`);
  },

  deleteHistory: (id: number) => request<HistoryDeleteResponse>(`/history/${id}`, { method: "DELETE" }),
};
