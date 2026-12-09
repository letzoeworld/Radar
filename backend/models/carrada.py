from typing import Literal

from pydantic import BaseModel, Field

from models.radar import RadarMetricSet


class CarradaFrameRef(BaseModel):
    frame: str
    instance_count: int


class CarradaSequence(BaseModel):
    name: str
    frame_count: int
    annotated_count: int
    frames: list[CarradaFrameRef]


class CarradaDataset(BaseModel):
    id: str
    original_filename: str
    size_bytes: int
    has_annotations: bool
    sequence_count: int
    frame_count: int
    sequences: list[CarradaSequence]
    created_at: str


class CarradaDatasetSummary(BaseModel):
    id: str
    original_filename: str
    size_bytes: int
    has_annotations: bool
    sequence_count: int
    frame_count: int
    created_at: str


class CarradaInstance(BaseModel):
    instance_id: str
    label: str | None = None
    sparse_points: int
    dense_points: int
    box: list[int]
    sparse: list[list[int]] = []
    annotated_box: list[int] = []


class CarradaFrame(BaseModel):
    dataset_id: str
    sequence: str
    frame: str
    source_shape: list[int]
    display_shape: list[int]
    range_angle: list[list[float]]
    mask: list[list[int]]
    mask_coverage: float
    normalization: str
    instances: list[CarradaInstance]


class ModelCheckpoint(BaseModel):
    id: str
    original_filename: str
    size_bytes: int
    format: Literal["state_dict", "torchscript"]
    base_channels: int | None = None
    parameter_count: int
    note: str
    created_at: str


class InferenceRequest(BaseModel):
    dataset_id: str | None = None
    sequence: str | None = None
    frame: str | None = None
    radar_file_id: str | None = None
    annotation_file_id: str | None = None
    checkpoint_id: str | None = None
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    log: bool = True


class InferenceComponent(BaseModel):
    id: int
    center_range_bin: int
    center_angle_bin: int
    approx_range_m: float
    approx_azimuth_deg: float
    area_bins: int
    mean_confidence: float
    box: list[int]


class InferenceResult(BaseModel):
    mode: Literal["checkpoint", "educational_fallback"]
    source_label: str
    checkpoint_filename: str | None = None
    source_shape: list[int]
    display_shape: list[int]
    range_angle: list[list[float]]
    probability: list[list[float]]
    prediction_mask: list[list[int]]
    ground_truth_mask: list[list[int]] | None = None
    metrics: RadarMetricSet | None = None
    components: list[InferenceComponent]
    threshold: float
    latency_ms: float
    notes: list[str]
    experiment_id: str | None = None


class BatchEvalRequest(BaseModel):
    dataset_id: str
    sequence: str | None = None  # None evaluates every sequence
    checkpoint_id: str | None = None
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    include_masks: bool = True
    log: bool = True


class FrameEval(BaseModel):
    frame: str
    has_truth: bool
    iou: float | None = None
    f1_score: float | None = None
    precision: float | None = None
    recall: float | None = None
    components: int
    prediction_mask: list[list[int]] | None = None


class SequenceEval(BaseModel):
    name: str
    evaluated_frames: int
    total_frames: int
    mean_iou: float | None = None
    mean_f1: float | None = None
    mean_precision: float | None = None
    mean_recall: float | None = None
    frames: list[FrameEval]


class BatchEvalResult(BaseModel):
    dataset_id: str
    mode: Literal["checkpoint", "educational_fallback"]
    checkpoint_filename: str | None = None
    threshold: float
    display_shape: list[int]
    sequences: list[SequenceEval]
    overall_mean_iou: float | None = None
    overall_mean_f1: float | None = None
    overall_mean_precision: float | None = None
    overall_mean_recall: float | None = None
    latency_ms: float
    experiment_id: str | None = None


class ExperimentLogEntry(BaseModel):
    id: str
    kind: Literal["inference", "batch"]
    status: Literal["pending", "committed", "failed", "disabled"]
    mode: str
    checkpoint_filename: str | None = None
    source_label: str
    threshold: float
    mean_iou: float | None = None
    mean_f1: float | None = None
    mean_precision: float | None = None
    mean_recall: float | None = None
    frames_evaluated: int
    repo_path: str | None = None
    commit_url: str | None = None
    error: str | None = None
    created_at: str
