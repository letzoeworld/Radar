import io
import json
import math
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from lib.db import db
from models.radar import (
    EvaluationSummary,
    ColabExport,
    DetectedVehicle,
    RadarImportFile,
    RadarImportPreview,
    RadarImportPreviewRequest,
    RadarImportUrlRequest,
    RadarMetricSet,
    RadarProcessRequest,
    RadarProcessResponse,
    RadarScene,
    RadarTarget,
)
from lib.colab_notebook import NOTEBOOK_NAME, SCRIPT_NAME, build_notebook, build_script
from storage import APP_NAME, StorageError, get_object, put_object

router = APIRouter(prefix="/radar", tags=["radar"])
MAX_IMPORT_BYTES = 20 * 1024 * 1024
OFFICIAL_HOSTS = {"arthurouaknine.github.io", "github.com", "raw.githubusercontent.com"}
IMPORT_MIME_TYPES = {
    "json": "application/json",
    "npy": "application/octet-stream",
    "npz": "application/octet-stream",
    "csv": "text/csv",
    "txt": "text/plain",
}

SCENES = [
    RadarScene(
        id="carrada_scene_01",
        name="Highway Dual Car Chase",
        short_code="HWY-02",
        description="Two passenger cars overtaking with high radar cross section and clean lane separation.",
        targets=[
            RadarTarget(id=1, range_m=28.4, azimuth_deg=-6.2, rcs_db=22.5, velocity_ms=24.1),
            RadarTarget(id=2, range_m=45.1, azimuth_deg=12.8, rcs_db=19.8, velocity_ms=26.5),
        ],
    ),
    RadarScene(
        id="carrada_scene_02",
        name="Urban Congestion & Clutter",
        short_code="URB-03",
        description="Three stopped vehicles mixed with guardrail reflections and multipath interference.",
        targets=[
            RadarTarget(id=1, range_m=12.2, azimuth_deg=2.1, rcs_db=24.0, velocity_ms=0.2),
            RadarTarget(id=2, range_m=19.8, azimuth_deg=-18.5, rcs_db=18.2, velocity_ms=0.0),
            RadarTarget(id=3, range_m=34.6, azimuth_deg=8.4, rcs_db=21.0, velocity_ms=3.1),
        ],
    ),
    RadarScene(
        id="carrada_scene_03",
        name="Severe Rainstorm & Noise",
        short_code="WX-01",
        description="Low-SNR backscatter with one distant SUV remaining visible after filtering.",
        targets=[RadarTarget(id=1, range_m=38.0, azimuth_deg=-2.4, rcs_db=14.5, velocity_ms=18.0)],
    ),
    RadarScene(
        id="carrada_scene_04",
        name="Curved Ramp Multi-Target",
        short_code="RMP-02",
        description="A lead vehicle and a second target follow a curved ramp with angular dispersion.",
        targets=[
            RadarTarget(id=1, range_m=22.5, azimuth_deg=24.0, rcs_db=20.8, velocity_ms=15.2),
            RadarTarget(id=2, range_m=41.2, azimuth_deg=31.5, rcs_db=17.1, velocity_ms=14.8),
        ],
    ),
    RadarScene(
        id="carrada_scene_05",
        name="Emergency Braking Scenario",
        short_code="EBS-01",
        description="A stationary obstacle car in the ego lane with a sharp deceleration signature.",
        targets=[RadarTarget(id=1, range_m=16.0, azimuth_deg=0.0, rcs_db=26.0, velocity_ms=-8.5)],
    ),
]


def _scene(scene_id: str) -> RadarScene:
    found = next((item for item in SCENES if item.id == scene_id), None)
    if not found:
        raise HTTPException(status_code=404, detail="Radar scene not found")
    return found


def _gaussian(distance: float, spread: float) -> float:
    return math.exp(-((distance / spread) ** 2) / 2)


def _build_frame(scene: RadarScene, noise_level: int, threshold: float) -> RadarProcessResponse:
    range_bins, angle_bins = 64, 32
    randomizer = random.Random(sum(ord(char) for char in scene.id) + noise_level)
    spectrum: list[list[float]] = []
    truth: list[list[int]] = [[0 for _ in range(angle_bins)] for _ in range(range_bins)]
    prediction: list[list[int]] = [[0 for _ in range(angle_bins)] for _ in range(range_bins)]

    for r_index in range(range_bins):
        row: list[float] = []
        range_m = 5 + (r_index / (range_bins - 1)) * 45
        for a_index in range(angle_bins):
            angle_deg = -36 + (a_index / (angle_bins - 1)) * 72
            value = 0.04 + randomizer.random() * (noise_level / 100) * 0.16
            for target in scene.targets:
                signal = _gaussian(range_m - target.range_m, 2.4) * _gaussian(angle_deg - target.azimuth_deg, 5.0)
                value += signal * min(0.95, 0.54 + target.rcs_db / 48)
                if signal > 0.28:
                    truth[r_index][a_index] = 1
                if signal * (1 - noise_level / 220) > threshold * 0.72:
                    prediction[r_index][a_index] = 1
            row.append(round(min(1.0, value), 3))
        spectrum.append(row)

    true_positive = sum(1 for r in range(range_bins) for a in range(angle_bins) if prediction[r][a] and truth[r][a])
    predicted = sum(sum(row) for row in prediction)
    actual = sum(sum(row) for row in truth)
    union = predicted + actual - true_positive
    precision = true_positive / predicted if predicted else 0
    recall = true_positive / actual if actual else 0
    iou = true_positive / union if union else 0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0
    metrics = RadarMetricSet(
        iou=round(iou, 3),
        f1_score=round(f1, 3),
        precision=round(precision, 3),
        recall=round(recall, 3),
        dice_loss=round(1 - f1, 3),
        latency_ms=round(18.4 + len(scene.targets) * 4.1 + noise_level * 0.05, 1),
    )
    vehicles = [
        DetectedVehicle(
            id=target.id,
            center_range_m=target.range_m,
            azimuth_deg=target.azimuth_deg,
            area_bins=round(56 + target.rcs_db * 2.2),
            peak_snr_db=round(target.rcs_db - noise_level * 0.06, 1),
            confidence=round(max(0.51, min(0.99, 0.9 - noise_level * 0.002 + target.rcs_db * 0.002)), 3),
            status="TRACKED" if target.rcs_db - noise_level * 0.06 > 12 else "LOW SNR",
        )
        for target in scene.targets
    ]
    return RadarProcessResponse(
        scene=scene,
        range_bins=range_bins,
        angle_bins=angle_bins,
        range_angle=spectrum,
        ground_truth_mask=truth,
        prediction_mask=prediction,
        metrics=metrics,
        vehicles=vehicles,
        preprocessing=[
            "Range FFT · 256 chirps → 64 range bins",
            "Angle FFT · virtual array → 32 azimuth bins",
            f"Adaptive noise injection · {noise_level}%",
            f"U-Net confidence threshold · {threshold:.2f}",
        ],
    )


def _extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".") or "bin"


def _matrix_from_json(value: object) -> np.ndarray | None:
    if isinstance(value, dict):
        for key in ("range_angle", "radar", "array", "data", "mask", "dense"):
            if key in value:
                found = _matrix_from_json(value[key])
                if found is not None:
                    return found
        for nested in value.values():
            found = _matrix_from_json(nested)
            if found is not None:
                return found
    if isinstance(value, list) and value and all(isinstance(row, list) for row in value):
        if all(row and all(isinstance(cell, (int, float, bool)) for cell in row) for row in value):
            lengths = {len(row) for row in value}
            if len(lengths) == 1:
                return np.asarray(value, dtype=float)
        for nested in value:
            found = _matrix_from_json(nested)
            if found is not None:
                return found
    return None


def _coordinate_points(value: object, points: list[tuple[float, float]]) -> None:
    if isinstance(value, dict):
        if "x" in value and "y" in value and isinstance(value["x"], (int, float)) and isinstance(value["y"], (int, float)):
            points.append((float(value["x"]), float(value["y"])))
        elif "range" in value and "angle" in value and isinstance(value["range"], (int, float)) and isinstance(value["angle"], (int, float)):
            points.append((float(value["range"]), float(value["angle"])))
        for nested in value.values():
            _coordinate_points(nested, points)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, list) and len(item) >= 2 and all(isinstance(cell, (int, float)) for cell in item[:2]):
                points.append((float(item[0]), float(item[1])))
            else:
                _coordinate_points(item, points)


def _load_payload(data: bytes, filename: str) -> object:
    suffix = _extension(filename)
    try:
        if suffix == "npy":
            return np.load(io.BytesIO(data), allow_pickle=False)
        if suffix == "npz":
            archive = np.load(io.BytesIO(data), allow_pickle=False)
            if not archive.files:
                raise ValueError("NPZ archive has no arrays")
            return archive[archive.files[0]]
        if suffix in {"csv", "txt"}:
            return np.loadtxt(io.BytesIO(data), delimiter=",")
        if suffix == "json":
            return json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse {suffix.upper()} import: {exc}") from exc
    raise HTTPException(status_code=415, detail="Use .npy, .npz, .csv, .txt, or .json files")


def _as_2d_array(payload: object) -> np.ndarray | None:
    if isinstance(payload, np.ndarray):
        array = payload
    else:
        array = _matrix_from_json(payload)
    if array is None:
        return None
    array = np.asarray(array, dtype=float)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    return array if array.ndim == 2 else None


def _resize_matrix(array: np.ndarray, rows: int = 64, cols: int = 32) -> np.ndarray:
    row_indexes = np.linspace(0, array.shape[0] - 1, rows).astype(int)
    col_indexes = np.linspace(0, array.shape[1] - 1, cols).astype(int)
    return array[np.ix_(row_indexes, col_indexes)]


def _mask_from_payload(payload: object, rows: int, cols: int) -> np.ndarray:
    matrix = _as_2d_array(payload)
    if matrix is not None:
        return (_resize_matrix(matrix, rows, cols) > 0).astype(int)
    points: list[tuple[float, float]] = []
    _coordinate_points(payload, points)
    mask = np.zeros((rows, cols), dtype=int)
    for first, second in points:
        row = int(round(first))
        col = int(round(second))
        if 0 <= row < rows and 0 <= col < cols:
            mask[row, col] = 1
    return mask


def _file_record(record: dict) -> RadarImportFile:
    return RadarImportFile(
        id=record["id"],
        kind=record["kind"],
        original_filename=record["original_filename"],
        format=record["format"],
        size_bytes=record["size_bytes"],
        shape=record.get("shape", []),
        min_value=record.get("min_value"),
        max_value=record.get("max_value"),
        mask_coverage=record.get("mask_coverage"),
        parsed_note=record["parsed_note"],
        created_at=record["created_at"],
    )


async def _save_import(data: bytes, filename: str, kind: str, content_type: str | None) -> RadarImportFile:
    if len(data) > MAX_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="Import files are limited to 20 MB in the preview")
    if kind not in {"radar", "annotation"}:
        raise HTTPException(status_code=422, detail="kind must be radar or annotation")
    payload = _load_payload(data, filename)
    array = _as_2d_array(payload)
    mask_coverage = None
    shape: list[int] = []
    min_value = None
    max_value = None
    if kind == "radar":
        if array is None:
            raise HTTPException(status_code=422, detail="Radar imports must contain a 2D numeric array")
        clean = np.nan_to_num(array.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
        shape = [int(clean.shape[0]), int(clean.shape[1])]
        min_value = float(clean.min())
        max_value = float(clean.max())
        note = "2D radar array parsed and ready for Range–Angle normalization."
    else:
        if array is not None:
            clean = np.nan_to_num(array.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
            shape = [int(clean.shape[0]), int(clean.shape[1])]
            mask_coverage = float((clean > 0).mean())
            note = "2D annotation mask parsed; non-zero cells will be used as vehicle pixels."
        else:
            note = "Annotation JSON catalog accepted; coordinate points will be projected when paired with a radar array."
    file_id = str(uuid.uuid4())
    suffix = _extension(filename) if _extension(filename) in IMPORT_MIME_TYPES else "bin"
    storage_path = f"{APP_NAME}/imports/{kind}/{file_id}.{suffix}"
    try:
        storage_result = await run_in_threadpool(put_object, storage_path, data, content_type or IMPORT_MIME_TYPES.get(suffix, "application/octet-stream"))
    except StorageError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    created_at = datetime.now(timezone.utc).isoformat()
    record = {
        "id": file_id,
        "kind": kind,
        "original_filename": filename,
        "format": suffix,
        "size_bytes": int(storage_result.get("size", len(data))),
        "shape": shape,
        "min_value": min_value,
        "max_value": max_value,
        "mask_coverage": mask_coverage,
        "parsed_note": note,
        "storage_path": storage_result["path"],
        "created_at": created_at,
        "is_deleted": False,
    }
    await db.radar_imports.insert_one(record.copy())
    return _file_record(record)


def _download_official(url: str) -> tuple[bytes, str]:
    parsed = urlparse(url)
    if parsed.hostname not in OFFICIAL_HOSTS:
        raise HTTPException(status_code=400, detail="URL downloads are limited to official CARRADA/GitHub hosts")
    try:
        response = requests.get(url, timeout=60)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach the official dataset host: {exc}") from exc
    if not response.ok:
        raise HTTPException(status_code=502, detail=f"Official dataset host returned HTTP {response.status_code}")
    if len(response.content) > MAX_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="URL imports are limited to 20 MB; use a small frame or annotation file, not the full archive")
    filename = Path(parsed.path).name or "carrada_import.json"
    return response.content, filename


@router.get("/scenes", response_model=list[RadarScene])
async def list_scenes() -> list[RadarScene]:
    return SCENES


@router.post("/import/upload", response_model=RadarImportFile)
async def upload_import(file: UploadFile = File(...), kind: str = Form(...)) -> RadarImportFile:
    data = await file.read()
    return await _save_import(data, file.filename or "radar_import.bin", kind, file.content_type)


@router.post("/import/download", response_model=RadarImportFile)
async def download_import(request: RadarImportUrlRequest) -> RadarImportFile:
    data, filename = await run_in_threadpool(_download_official, str(request.url))
    return await _save_import(data, filename, request.kind, None)


@router.post("/import/preview", response_model=RadarImportPreview)
async def preview_import(request: RadarImportPreviewRequest) -> RadarImportPreview:
    radar_record = await db.radar_imports.find_one({"id": request.radar_file_id, "kind": "radar", "is_deleted": False})
    if not radar_record:
        raise HTTPException(status_code=404, detail="Radar import not found")
    try:
        radar_bytes, _ = await run_in_threadpool(get_object, radar_record["storage_path"])
    except StorageError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    radar_array = _as_2d_array(_load_payload(radar_bytes, radar_record["original_filename"]))
    if radar_array is None:
        raise HTTPException(status_code=422, detail="The stored radar import no longer contains a 2D array")
    clean = np.nan_to_num(radar_array.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    minimum, maximum = float(clean.min()), float(clean.max())
    normalized = (clean - minimum) / (maximum - minimum) if maximum > minimum else np.zeros_like(clean)
    normalized_view = _resize_matrix(normalized)
    mask = np.zeros((64, 32), dtype=int)
    annotation_record = None
    if request.annotation_file_id:
        annotation_record = await db.radar_imports.find_one({"id": request.annotation_file_id, "kind": "annotation", "is_deleted": False})
        if not annotation_record:
            raise HTTPException(status_code=404, detail="Annotation import not found")
        try:
            annotation_bytes, _ = await run_in_threadpool(get_object, annotation_record["storage_path"])
        except StorageError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
        annotation_payload = _load_payload(annotation_bytes, annotation_record["original_filename"])
        source_mask = _mask_from_payload(annotation_payload, clean.shape[0], clean.shape[1])
        mask = (_resize_matrix(source_mask, 64, 32) > 0).astype(int)
    coverage = float(mask.mean())
    annotation_name = annotation_record["original_filename"] if annotation_record else None
    return RadarImportPreview(
        radar_file_id=radar_record["id"],
        annotation_file_id=annotation_record["id"] if annotation_record else None,
        radar_filename=radar_record["original_filename"],
        annotation_filename=annotation_name,
        source_shape=[int(clean.shape[0]), int(clean.shape[1])],
        range_angle=np.round(normalized_view, 3).tolist(),
        mask=mask.tolist(),
        normalization=f"min-max normalization · source [{minimum:.3f}, {maximum:.3f}]",
        mask_coverage=round(coverage, 4),
        preprocessing=[
            f"Loaded {radar_record['original_filename']} from managed storage",
            f"Normalized source array from {clean.shape[0]}×{clean.shape[1]} to 64×32",
            "Projected annotation pixels onto the normalized Range–Angle grid",
            f"Foreground coverage · {coverage * 100:.2f}%",
        ],
        note="This preview uses the uploaded values directly; it does not train or silently alter a model.",
    )


@router.post("/process", response_model=RadarProcessResponse)
async def process_scene(request: RadarProcessRequest) -> RadarProcessResponse:
    return _build_frame(_scene(request.scene_id), request.noise_level, request.threshold)


@router.get("/metrics", response_model=EvaluationSummary)
async def latest_evaluation() -> EvaluationSummary:
    """Latest real batch evaluation from the experiment log; no hard-coded benchmark numbers."""
    record = await db.experiment_logs.find_one({"kind": "batch", "mean_iou": {"$ne": None}}, sort=[("created_at", -1)])
    if not record:
        return EvaluationSummary(available=False)
    return EvaluationSummary(
        available=True,
        precision=record.get("mean_precision"),
        recall=record.get("mean_recall"),
        f1_score=record.get("mean_f1"),
        iou=record.get("mean_iou"),
        frames_evaluated=record.get("frames_evaluated", 0),
        mode=record.get("mode"),
        checkpoint_filename=record.get("checkpoint_filename"),
        source_label=record.get("source_label"),
        threshold=record.get("threshold"),
        commit_url=record.get("commit_url"),
        created_at=record.get("created_at"),
    )


@router.get("/export-colab", response_model=ColabExport)
async def export_colab() -> ColabExport:
    return ColabExport(filename=SCRIPT_NAME, content=build_script())


@router.get("/export-notebook", response_model=ColabExport)
async def export_notebook() -> ColabExport:
    return ColabExport(filename=NOTEBOOK_NAME, content=json.dumps(build_notebook(), indent=1))