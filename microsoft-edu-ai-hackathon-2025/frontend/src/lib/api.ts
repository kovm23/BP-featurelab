// =====================================================
// API URL KONFIGURACE
// =====================================================
const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export const DISCOVER_URL = `${API_BASE}/discover`;
export const EXTRACT_URL = `${API_BASE}/extract`;
export const TRAIN_URL = `${API_BASE}/train`;
export const PREDICT_URL = `${API_BASE}/predict`;
export const EXTRACT_LOCAL_URL = `${API_BASE}/extract-local`;
export const RESET_URL = `${API_BASE}/reset`;
export const STATE_URL = `${API_BASE}/state`;
export const HEALTH_URL = `${API_BASE}/health`;
export const QUEUE_INFO_URL = `${API_BASE}/queue-info`;
export const EXPORT_SESSION_URL = `${API_BASE}/export-session`;
export const IMPORT_SESSION_URL = `${API_BASE}/import-session`;
export const EXPORT_CONFUSION_MATRIX_URL = `${API_BASE}/export-confusion-matrix`;
export const REPEATABILITY_TEST_URL = `${API_BASE}/repeatability-test`;
export const STATUS_URL = (jobId: string) =>
  `${API_BASE}/status/${encodeURIComponent(jobId)}`;

export interface LlmEndpointConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  temperature?: number;
}

export const DEFAULT_LLM_ENDPOINT: LlmEndpointConfig = {
  baseUrl: "https://litellm.vse.cz",
  apiKey: "",
  model: "qwen3-vl:32b",
  temperature: 0.1,
};

export const CUSTOM_MODEL_ID = "__custom__";

// =====================================================
// SESSION — perzistentní X-Session-ID header
// =====================================================

const _SESSION_KEY = "ml_session_id";

function getSessionId(): string {
  let id = localStorage.getItem(_SESSION_KEY);
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem(_SESSION_KEY, id);
  }
  return id;
}

/** Returns the X-Session-ID header object to spread into fetch options. */
export function sessionHeaders(): Record<string, string> {
  return { "X-Session-ID": getSessionId() };
}

export async function fetchJson<T>(
  input: RequestInfo | URL,
  init?: RequestInit
): Promise<T> {
  const response = await fetch(input, init);
  if (!response.ok) {
    let errorMessage = response.status === 503
      ? "Backend sluzba je momentalne nedostupna (HTTP 503). Zkuste to za chvili; pokud problem trva, zkontrolujte serverove logy."
      : `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json() as { error?: string; message?: string; request_id?: string };
      errorMessage = payload.error || payload.message || errorMessage;
      if (payload.request_id) errorMessage += ` (request ID: ${payload.request_id})`;
    } catch {
      // Fall back to the HTTP status when the response body is not JSON.
    }
    throw new Error(errorMessage);
  }
  return response.json() as Promise<T>;
}

// =====================================================
// KONFIGURACE MODELŮ
// =====================================================
export const AVAILABLE_MODELS = [
  { id: "qwen3-vl:32b", name: "Qwen3 VL 32B", type: "local" as const },
  { id: "qwen3-vl:32b-instruct", name: "Qwen3 VL 32B Instruct", type: "local" as const },
  { id: "qwen3.5:122b", name: "Qwen3.5 122B", type: "local" as const },
  { id: CUSTOM_MODEL_ID, name: "LiteLLM endpoint…", type: "custom" as const },
];

// =====================================================
// TYPY
// =====================================================
export type FileType = "text" | "image" | "video" | "archive";
export type FeatureSpecValue = [number, number] | string[];
export type FeatureSpec = Record<string, FeatureSpecValue>;

export interface ProcessingResult {
  type?: FileType;
  status?: string;
  description?: string;
  job_id?: string;
  outputs?: Record<string, unknown>;
  key_frame_analysis?: {
    outputs?: Record<string, unknown>;
    transcription?: string;
  };
  feature_specification?: string | Record<string, unknown>;
  tabular_output?: Record<
    string,
    { transcript?: string; [k: string]: unknown }
  >;
  transcriptions?: Record<string, string>;
  transcription?: string;
  transcript?: string;
  asr?: { text?: string };
  [key: string]: unknown;
}

export interface BackendOk {
  message: string;
  files: string[];
  processing: ProcessingResult;
}

// =====================================================
// ML PIPELINE TYPY
// =====================================================

export interface ExtractDetails {
  status: string;
  dataset_type: string;
  dataset_X: Record<string, unknown>[];
  feature_spec: FeatureSpec;
  rows_count: number;
  dataset_Y_columns?: string[];
  clamped_count?: number;
}

export interface TrainResult {
  status: string;
  target_mode?: TargetMode;
  mse?: number;
  cv_mse?: number;
  cv_std?: number;
  cv_mae?: number;
  /** Out-of-sample R² vs. the mean predictor (regression). */
  cv_r2?: number | null;
  cv_baseline_mse?: number | null;
  cv_repeats?: number | null;
  /** e.g. { cv_accuracy_std: 0.05, ... } (classification). */
  cv_metric_std?: Record<string, number>;
  /** Per-model CV scores: { ensemble|rulekit|rf|gbt: { metric: { mean, std } } }. */
  cv_ablation?: Record<string, Record<string, { mean: number; std: number }>> | null;
  train_accuracy?: number;
  train_balanced_accuracy?: number;
  train_f1_macro?: number;
  train_mcc?: number;
  train_baseline_accuracy?: number;
  train_majority_class?: string;
  cv_accuracy?: number;
  cv_balanced_accuracy?: number;
  cv_f1_macro?: number;
  cv_precision_macro?: number;
  cv_recall_macro?: number;
  cv_mcc?: number;
  cv_folds?: number;
  rules_count?: number;
  rules?: string[];
  feature_spec?: FeatureSpec;
  feature_importance?: {
    rulekit?: Record<string, number>;
  };
  warnings?: string[];
  training_data_X?: Record<string, unknown>[];
  error?: string;
}

export interface PipelineState {
  feature_spec: FeatureSpec;
  target_variable: string;
  target_mode?: TargetMode;
  is_trained: boolean;
  completed_phases: number[];
  suggested_step: number;
  training_rows: number;
  testing_rows: number;
  training_data_X: Record<string, unknown>[] | null;
  testing_data_X: Record<string, unknown>[] | null;
  dataset_Y_columns: string[] | null;
  train_result: TrainResult | null;
  predictions: PredictionItem[] | null;
  prediction_metrics: PredictionMetrics | null;
}

export interface PredictionItem {
  media_name: string;
  predicted_score?: number;
  actual_score?: number;
  predicted_label?: string;
  actual_label?: string;
  confidence?: number | null;
  ensemble_override?: boolean;
  rulekit_prediction?: string | null;
  rf_prediction?: string | null;
  gbt_prediction?: string | null;
  confidence_breakdown?: ConfidenceBreakdown | null;
  rule_applied: string;
  top_rules?: string[];
  extracted_features: Record<string, unknown>;
}

export interface ConfidenceDetail {
  label?: string | null;
  confidence?: number | null;
}

export interface ConfidenceBreakdown {
  final?: ConfidenceDetail | null;
  rulekit?: ConfidenceDetail | null;
  rf?: ConfidenceDetail | null;
  gbt?: ConfidenceDetail | null;
}

export interface PredictionMetrics {
  mode?: TargetMode;
  mse?: number;
  mae?: number;
  correlation?: number | null;
  accuracy?: number;
  balanced_accuracy?: number;
  f1_macro?: number;
  precision_macro?: number;
  recall_macro?: number;
  mcc?: number;
  baseline_accuracy?: number;
  majority_class?: string;
  labels?: string[];
  confusion_matrix?: number[][];
  class_metrics?: Array<{
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  avg_confidence?: number | null;
  correct_confidence_avg?: number | null;
  incorrect_confidence_avg?: number | null;
  matched_count: number;
  total_count: number;
}

export type TargetMode = "regression" | "classification";

export interface PredictDetails {
  status: string;
  predictions: PredictionItem[];
  metrics: PredictionMetrics | null;
  count: number;
}

export type StatusPayload = {
  progress: number;
  stage?: string;
  done?: boolean;
  error?: string;
  details?: ExtractDetails | TrainResult | PredictDetails;
  suggested_features?: FeatureSpec;
};

// =====================================================
// STYLE KONSTANTY
// =====================================================
export const TYPE_STYLES: Record<
  FileType,
  { chip: string; accent: string; border: string; label: string }
> = {
  image: {
    chip: "bg-blue-50 text-blue-900",
    accent: "bg-blue-500",
    border: "border-blue-300",
    label: "Obrázky",
  },
  video: {
    chip: "bg-green-50 text-green-900",
    accent: "bg-green-500",
    border: "border-green-300",
    label: "Video",
  },
  text: {
    chip: "bg-red-50 text-red-900",
    accent: "bg-red-500",
    border: "border-red-300",
    label: "PDF",
  },
  archive: {
    chip: "bg-amber-50 text-amber-900",
    accent: "bg-amber-500",
    border: "border-amber-300",
    label: "ZIP",
  },
};

export const EXT_GROUPS: Record<FileType, string[]> = {
  text: [".pdf", ".txt", ".md", ".csv"],
  image: [".png", ".jpg", ".jpeg", ".webp", ".heic", ".gif"],
  video: [".mp4", ".avi", ".mov", ".mkv"],
  archive: [".zip"],
};
