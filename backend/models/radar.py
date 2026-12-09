from typing import Literal

from pydantic import AnyHttpUrl, BaseModel, Field


class RadarTarget(BaseModel):
    id: int
    range_m: float
    azimuth_deg: float
    rcs_db: float
    velocity_ms: float


class RadarScene(BaseModel):
    id: str
    name: str
    short_code: str
    description: str
    targets: list[RadarTarget]


class RadarProcessRequest(BaseModel):
    scene_id: str = "carrada_scene_01"
    noise_level: int = Field(default=18, ge=0, le=100)
    threshold: float = Field(default=0.5, ge=0.1, le=0.9)


class RadarMetricSet(BaseModel):
    iou: float
    f1_score: float
    precision: float
    recall: float
    dice_loss: float
    latency_ms: float


class DetectedVehicle(BaseModel):
    id: int
    center_range_m: float
    azimuth_deg: float
    area_bins: int
    peak_snr_db: float
    confidence: float
    status: str


class RadarProcessResponse(BaseModel):
    scene: RadarScene
    range_bins: int
    angle_bins: int
    range_angle: list[list[float]]
    ground_truth_mask: list[list[int]]
    prediction_mask: list[list[int]]
    metrics: RadarMetricSet
    vehicles: list[DetectedVehicle]
    preprocessing: list[str]


class EvaluationSummary(BaseModel):
    """Latest real batch evaluation (pixel-level, averaged over annotated frames), or available=False."""
    available: bool
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    iou: float | None = None
    frames_evaluated: int = 0
    mode: str | None = None
    checkpoint_filename: str | None = None
    source_label: str | None = None
    threshold: float | None = None
    commit_url: str | None = None
    created_at: str | None = None


class ColabExport(BaseModel):
    filename: str
    content: str


class RadarImportFile(BaseModel):
    id: str
    kind: Literal["radar", "annotation"]
    original_filename: str
    format: str
    size_bytes: int
    shape: list[int]
    min_value: float | None = None
    max_value: float | None = None
    mask_coverage: float | None = None
    parsed_note: str
    created_at: str


class RadarImportUrlRequest(BaseModel):
    url: AnyHttpUrl
    kind: Literal["radar", "annotation"]


class RadarImportPreviewRequest(BaseModel):
    radar_file_id: str
    annotation_file_id: str | None = None


class RadarImportPreview(BaseModel):
    radar_file_id: str
    annotation_file_id: str | None = None
    radar_filename: str
    annotation_filename: str | None = None
    source_shape: list[int]
    range_angle: list[list[float]]
    mask: list[list[int]]
    normalization: str
    mask_coverage: float
    preprocessing: list[str]
    note: str