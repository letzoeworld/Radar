// Hand-written mirrors of backend/models/carrada.py and the RadarMetricSet in backend/models/radar.py.

export interface RadarMetricSet {
  iou: number;
  f1_score: number;
  precision: number;
  recall: number;
  dice_loss: number;
  latency_ms: number;
}

export interface CarradaFrameRef {
  frame: string;
  instance_count: number;
}

export interface CarradaSequence {
  name: string;
  frame_count: number;
  annotated_count: number;
  frames: CarradaFrameRef[];
}

export interface CarradaDataset {
  id: string;
  original_filename: string;
  size_bytes: number;
  has_annotations: boolean;
  sequence_count: number;
  frame_count: number;
  sequences: CarradaSequence[];
  created_at: string;
}

export type CarradaDatasetSummary = Omit<CarradaDataset, "sequences">;

export interface CarradaInstance {
  instance_id: string;
  label: string | null;
  sparse_points: number;
  dense_points: number;
  box: number[];
  sparse: number[][];
  annotated_box: number[];
}

export interface CarradaFrame {
  dataset_id: string;
  sequence: string;
  frame: string;
  source_shape: number[];
  display_shape: number[];
  range_angle: number[][];
  mask: number[][];
  mask_coverage: number;
  normalization: string;
  instances: CarradaInstance[];
}

export interface ModelCheckpoint {
  id: string;
  original_filename: string;
  size_bytes: number;
  format: "state_dict" | "torchscript";
  base_channels: number | null;
  parameter_count: number;
  note: string;
  created_at: string;
}

export interface InferenceRequest {
  dataset_id?: string | null;
  sequence?: string | null;
  frame?: string | null;
  radar_file_id?: string | null;
  annotation_file_id?: string | null;
  checkpoint_id?: string | null;
  threshold: number;
  log?: boolean;
}

export interface InferenceComponent {
  id: number;
  center_range_bin: number;
  center_angle_bin: number;
  approx_range_m: number;
  approx_azimuth_deg: number;
  area_bins: number;
  mean_confidence: number;
  box: number[];
}

export interface InferenceResult {
  mode: "checkpoint" | "educational_fallback";
  source_label: string;
  checkpoint_filename: string | null;
  source_shape: number[];
  display_shape: number[];
  range_angle: number[][];
  probability: number[][];
  prediction_mask: number[][];
  ground_truth_mask: number[][] | null;
  metrics: RadarMetricSet | null;
  components: InferenceComponent[];
  threshold: number;
  latency_ms: number;
  notes: string[];
  experiment_id: string | null;
}

export interface FrameEval {
  frame: string;
  has_truth: boolean;
  iou: number | null;
  f1_score: number | null;
  precision: number | null;
  recall: number | null;
  components: number;
  prediction_mask: number[][] | null;
}

export interface SequenceEval {
  name: string;
  evaluated_frames: number;
  total_frames: number;
  mean_iou: number | null;
  mean_f1: number | null;
  mean_precision: number | null;
  mean_recall: number | null;
  frames: FrameEval[];
}

export interface BatchEvalResult {
  dataset_id: string;
  mode: "checkpoint" | "educational_fallback";
  checkpoint_filename: string | null;
  threshold: number;
  display_shape: number[];
  sequences: SequenceEval[];
  overall_mean_iou: number | null;
  overall_mean_f1: number | null;
  overall_mean_precision: number | null;
  overall_mean_recall: number | null;
  latency_ms: number;
  experiment_id: string | null;
}

export interface ExperimentLogEntry {
  id: string;
  kind: "inference" | "batch";
  status: "pending" | "committed" | "failed" | "disabled";
  mode: string;
  checkpoint_filename: string | null;
  source_label: string;
  threshold: number;
  mean_iou: number | null;
  mean_f1: number | null;
  mean_precision: number | null;
  mean_recall: number | null;
  frames_evaluated: number;
  repo_path: string | null;
  commit_url: string | null;
  error: string | null;
  created_at: string;
}

export function errorText(error: unknown, fallback: string): string {
  const body = (error as { body?: { detail?: unknown } } | null)?.body;
  if (typeof body?.detail === "string") return body.detail;
  if (Array.isArray(body?.detail)) return "The request was rejected: check the selected inputs.";
  return error instanceof Error && error.message ? error.message : fallback;
}

export function formatBytes(bytes: number): string {
  return bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${(bytes / 1024).toFixed(1)} KB`;
}

// Mirror of backend/models/radar.py EvaluationSummary (GET /api/radar/metrics).
export interface EvaluationSummary {
  available: boolean;
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
  iou: number | null;
  frames_evaluated: number;
  mode: string | null;
  checkpoint_filename: string | null;
  source_label: string | null;
  threshold: number | null;
  commit_url: string | null;
  created_at: string | null;
}
