"""Extracted-CARRADA folder browsing, checkpoint upload, and U-Net inference.

The official CARRADA layout is:
    Carrada/annotations_frame_oriented.json
    Carrada/<sequence>/range_angle_numpy/<frame>.npy
Annotations are keyed annotations[sequence][frame][instance]["range_angle"]["sparse"|"box"|"dense"],
with points given as [range_bin, angle_bin] matrix indices.
"""

import io
import json
import time
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import PurePosixPath

import numpy as np
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from pymongo import DESCENDING
from starlette.concurrency import run_in_threadpool

from lib import github_log
from lib.db import db
from models.carrada import (
    CarradaDataset,
    CarradaDatasetSummary,
    CarradaFrame,
    CarradaFrameRef,
    CarradaInstance,
    CarradaSequence,
    BatchEvalRequest,
    BatchEvalResult,
    ExperimentLogEntry,
    FrameEval,
    SequenceEval,
    InferenceComponent,
    InferenceRequest,
    InferenceResult,
    ModelCheckpoint,
)
from models.radar import RadarMetricSet
from routers.radar import _as_2d_array, _load_payload, _mask_from_payload
from storage import APP_NAME, StorageError, get_object, put_object

router = APIRouter(prefix="/radar", tags=["carrada"])

MAX_DATASET_BYTES = 50 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 50 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 600 * 1024 * 1024
MAX_ANNOTATION_BYTES = 150 * 1024 * 1024
DISPLAY_MAX = 128
DENSE_RADIUS = 3  # CARRADA AnnotationGenerator.get_mask: distance to an annotated point < 3 bins
RANGE_RES_M = 0.2  # CARRADA RA: 256 range bins at ~0.2 m

_zip_cache: "OrderedDict[str, bytes]" = OrderedDict()
_model_cache: "OrderedDict[str, object]" = OrderedDict()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cache_put(cache: OrderedDict, key: str, value: object, limit: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


async def _fetch_object(path: str) -> bytes:
    try:
        data, _ = await run_in_threadpool(get_object, path)
    except StorageError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc
    return data


async def _store_object(path: str, data: bytes, content_type: str) -> dict:
    try:
        return await run_in_threadpool(put_object, path, data, content_type)
    except StorageError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from exc


# ---------- array helpers ----------

def _clean_2d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=float)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise HTTPException(status_code=422, detail=f"Expected a 2D Range-Angle matrix, got shape {list(array.shape)}")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def _normalize(array: np.ndarray) -> tuple[np.ndarray, float, float]:
    low, high = float(array.min()), float(array.max())
    normalized = (array - low) / (high - low) if high > low else np.zeros_like(array)
    return normalized, low, high


def _display_shape(shape: tuple[int, int]) -> tuple[int, int]:
    rows, cols = shape
    return min(rows, DISPLAY_MAX), min(cols, DISPLAY_MAX)


def _block_reduce(array: np.ndarray, rows: int, cols: int, mode: str) -> np.ndarray:
    """Downsample by block mean (power) or block max (masks) so thin annotations survive."""
    row_edges = np.linspace(0, array.shape[0], rows + 1).astype(int)
    col_edges = np.linspace(0, array.shape[1], cols + 1).astype(int)
    out = np.zeros((rows, cols), dtype=float)
    for r in range(rows):
        r0, r1 = row_edges[r], max(row_edges[r + 1], row_edges[r] + 1)
        for c in range(cols):
            c0, c1 = col_edges[c], max(col_edges[c + 1], col_edges[c] + 1)
            block = array[r0:r1, c0:c1]
            out[r, c] = block.max() if mode == "max" else block.mean()
    return out


def _dilate_points(shape: tuple[int, int], points: list[list[int]], radius: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    offsets = [(dr, dc) for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1) if dr * dr + dc * dc < radius * radius]
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        row, col = int(point[0]), int(point[1])
        for dr, dc in offsets:
            rr, cc = row + dr, col + dc
            if 0 <= rr < shape[0] and 0 <= cc < shape[1]:
                mask[rr, cc] = True
    return mask


def _instances_mask(shape: tuple[int, int], frame_annotations: dict) -> tuple[np.ndarray, list[CarradaInstance]]:
    mask = np.zeros(shape, dtype=bool)
    instances: list[CarradaInstance] = []
    for instance_id, instance in frame_annotations.items():
        if not isinstance(instance, dict):
            continue
        ra = instance.get("range_angle") or {}
        dense = ra.get("dense") or []
        sparse = ra.get("sparse") or []
        points = dense or sparse
        if points:
            mask |= _dilate_points(shape, points, DENSE_RADIUS)
        all_points = np.asarray(points, dtype=int) if points else np.zeros((0, 2), dtype=int)
        box = [int(all_points[:, 0].min()), int(all_points[:, 1].min()), int(all_points[:, 0].max()), int(all_points[:, 1].max())] if len(all_points) else []
        label = instance.get("label") or instance.get("category") or instance.get("class")
        raw_box = ra.get("box") or []
        annotated_box = [int(raw_box[0][0]), int(raw_box[0][1]), int(raw_box[1][0]), int(raw_box[1][1])] if len(raw_box) == 2 and all(len(corner) >= 2 for corner in raw_box) else box
        sparse_list = [[int(pt[0]), int(pt[1])] for pt in sparse if isinstance(pt, (list, tuple)) and len(pt) >= 2][:500]
        instances.append(CarradaInstance(instance_id=str(instance_id), label=str(label) if label is not None else None, sparse_points=len(sparse), dense_points=len(dense), box=box, sparse=sparse_list, annotated_box=annotated_box))
    return mask, instances


# ---------- dataset zip indexing ----------

def _index_zip(data: bytes) -> tuple[dict, str | None]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=422, detail="Upload a .zip of the extracted CARRADA folder") from exc
    with archive:
        infos = archive.infolist()
        if sum(info.file_size for info in infos) > MAX_UNCOMPRESSED_BYTES:
            raise HTTPException(status_code=413, detail="Archive expands beyond 600 MB; zip fewer sequences or frames")
        frames: dict[str, dict[str, str]] = {}
        annotation_path: str | None = None
        for info in infos:
            if info.is_dir():
                continue
            parts = PurePosixPath(info.filename).parts
            if any(part.startswith("__MACOSX") or part.startswith(".") for part in parts):
                continue
            name = parts[-1]
            if name == "annotations_frame_oriented.json":
                if annotation_path is None or len(info.filename) < len(annotation_path):
                    annotation_path = info.filename
                continue
            if len(parts) >= 3 and name.endswith(".npy") and parts[-2].startswith("range_angle"):
                sequence, frame = parts[-3], name[:-4]
                existing = frames.setdefault(sequence, {}).get(frame)
                if existing is None or parts[-2] == "range_angle_numpy":
                    frames[sequence][frame] = info.filename
        annotations: dict = {}
        if annotation_path:
            if archive.getinfo(annotation_path).file_size > MAX_ANNOTATION_BYTES:
                raise HTTPException(status_code=413, detail="annotations_frame_oriented.json is too large for the preview")
            try:
                annotations = json.loads(archive.read(annotation_path).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=422, detail=f"Could not parse annotations_frame_oriented.json: {exc}") from exc
    if not frames:
        raise HTTPException(status_code=422, detail="No <sequence>/range_angle_numpy/<frame>.npy files found in the archive")
    index: dict = {}
    for sequence in sorted(frames):
        seq_annotations = annotations.get(sequence, {}) if isinstance(annotations, dict) else {}
        refs = []
        for frame in sorted(frames[sequence]):
            frame_annotations = seq_annotations.get(frame, {}) if isinstance(seq_annotations, dict) else {}
            refs.append({"frame": frame, "path": frames[sequence][frame], "instance_count": len(frame_annotations) if isinstance(frame_annotations, dict) else 0})
        index[sequence] = refs
    return index, annotation_path


def _dataset_model(record: dict) -> CarradaDataset:
    sequences = [
        CarradaSequence(
            name=name,
            frame_count=len(refs),
            annotated_count=sum(1 for ref in refs if ref["instance_count"] > 0),
            frames=[CarradaFrameRef(frame=ref["frame"], instance_count=ref["instance_count"]) for ref in refs],
        )
        for name, refs in record["index"].items()
    ]
    return CarradaDataset(
        id=record["id"],
        original_filename=record["original_filename"],
        size_bytes=record["size_bytes"],
        has_annotations=bool(record.get("annotation_path")),
        sequence_count=len(sequences),
        frame_count=sum(seq.frame_count for seq in sequences),
        sequences=sequences,
        created_at=record["created_at"],
    )


async def _dataset_record(dataset_id: str) -> dict:
    record = await db.carrada_datasets.find_one({"id": dataset_id, "is_deleted": False})
    if not record:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return record


async def _dataset_bytes(record: dict) -> bytes:
    cached = _zip_cache.get(record["id"])
    if cached is not None:
        _zip_cache.move_to_end(record["id"])
        return cached
    data = await _fetch_object(record["storage_path"])
    _cache_put(_zip_cache, record["id"], data, 2)
    return data


def _read_frame(data: bytes, record: dict, sequence: str, frame: str) -> tuple[np.ndarray, np.ndarray | None, list[CarradaInstance]]:
    refs = record["index"].get(sequence)
    if refs is None:
        raise HTTPException(status_code=404, detail="Sequence not found in dataset")
    ref = next((item for item in refs if item["frame"] == frame), None)
    if ref is None:
        raise HTTPException(status_code=404, detail="Frame not found in sequence")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        try:
            array = np.load(io.BytesIO(archive.read(ref["path"])), allow_pickle=False)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Could not read {ref['path']}: {exc}") from exc
        array = _clean_2d(array)
        mask = None
        instances: list[CarradaInstance] = []
        annotation_path = record.get("annotation_path")
        if annotation_path:
            annotations = json.loads(archive.read(annotation_path).decode("utf-8"))
            frame_annotations = annotations.get(sequence, {}).get(frame, {})
            if isinstance(frame_annotations, dict):
                mask_bool, instances = _instances_mask(array.shape, frame_annotations)
                mask = mask_bool.astype(int)
    return array, mask, instances


# ---------- checkpoint loading ----------

def _torch():
    try:
        import torch  # noqa: PLC0415 - heavy optional dependency, imported on demand
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="PyTorch is not installed on the server") from exc
    torch.set_num_threads(2)
    return torch


def _load_checkpoint(data: bytes) -> tuple[object, str, int | None]:
    torch = _torch()
    from lib.radar_unet import RadarUNet  # noqa: PLC0415

    try:
        model = torch.jit.load(io.BytesIO(data), map_location="cpu")
        model.eval()
        return model, "torchscript", None
    except Exception:  # not TorchScript: fall through to a weights-only state_dict
        pass
    try:
        state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Not a TorchScript model or weights-only state_dict: {exc}") from exc
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict) or "enc1.block.0.weight" not in {k.removeprefix("module.") for k in state}:
        raise HTTPException(status_code=422, detail="state_dict does not match RadarUNet (expected keys like enc1.block.0.weight). Train with the Colab script or upload a TorchScript export.")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    base = int(state["enc1.block.0.weight"].shape[0])
    model = RadarUNet(base=base)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=f"state_dict does not fit RadarUNet(base={base}): {str(exc)[:300]}") from exc
    model.eval()
    return model, "state_dict", base


def _validate_model(model: object) -> int:
    torch = _torch()
    with torch.no_grad():
        output = model(torch.zeros(1, 1, 32, 32))
    if tuple(output.shape) != (1, 1, 32, 32):
        raise HTTPException(status_code=422, detail=f"Model must map (N,1,H,W) to (N,1,H,W); got {list(output.shape)} for a 32×32 input")
    if hasattr(model, "parameters"):
        return int(sum(param.numel() for param in model.parameters()))
    return 0


def _checkpoint_model(record: dict) -> ModelCheckpoint:
    return ModelCheckpoint(
        id=record["id"],
        original_filename=record["original_filename"],
        size_bytes=record["size_bytes"],
        format=record["format"],
        base_channels=record.get("base_channels"),
        parameter_count=record["parameter_count"],
        note=record["note"],
        created_at=record["created_at"],
    )


async def _cached_model(record: dict) -> object:
    cached = _model_cache.get(record["id"])
    if cached is not None:
        _model_cache.move_to_end(record["id"])
        return cached
    data = await _fetch_object(record["storage_path"])
    model, _, _ = await run_in_threadpool(_load_checkpoint, data)
    _cache_put(_model_cache, record["id"], model, 3)
    return model


def _predict(model: object, normalized: np.ndarray) -> np.ndarray:
    torch = _torch()
    rows, cols = normalized.shape
    pad_r, pad_c = (-rows) % 8, (-cols) % 8
    padded = np.pad(normalized, ((0, pad_r), (0, pad_c)), mode="constant")
    with torch.no_grad():
        logits = model(torch.from_numpy(padded.astype(np.float32))[None, None])
    return torch.sigmoid(logits)[0, 0, :rows, :cols].numpy().astype(float)


def _fallback_probability(normalized: np.ndarray) -> np.ndarray:
    """Educational fallback: contrast against the frame's own background statistics (no learned weights)."""
    mean, std = float(normalized.mean()), float(normalized.std()) or 1.0
    z_score = (normalized - mean) / std
    return 1 / (1 + np.exp(-(z_score - 2.5) * 2))


# ---------- post-processing ----------

def _components(mask: np.ndarray, probability: np.ndarray) -> list[InferenceComponent]:
    rows, cols = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    found: list[tuple[int, list[tuple[int, int]]]] = []
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] or seen[r, c]:
                continue
            stack, cells = [(r, c)], []
            seen[r, c] = True
            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            stack.append((nr, nc))
            if len(cells) >= 3:
                found.append((len(cells), cells))
    found.sort(key=lambda item: item[0], reverse=True)
    result = []
    for index, (area, cells) in enumerate(found[:12], start=1):
        cell_rows = np.array([cell[0] for cell in cells])
        cell_cols = np.array([cell[1] for cell in cells])
        center_r, center_c = int(round(cell_rows.mean())), int(round(cell_cols.mean()))
        result.append(InferenceComponent(
            id=index,
            center_range_bin=center_r,
            center_angle_bin=center_c,
            approx_range_m=round(center_r * RANGE_RES_M * (256 / rows), 2),
            approx_azimuth_deg=round((center_c / max(cols - 1, 1)) * 180 - 90, 1),
            area_bins=area,
            mean_confidence=round(float(probability[cell_rows, cell_cols].mean()), 3),
            box=[int(cell_rows.min()), int(cell_cols.min()), int(cell_rows.max()), int(cell_cols.max())],
        ))
    return result


def _metrics(prediction: np.ndarray, truth: np.ndarray, latency_ms: float) -> RadarMetricSet:
    pred, gt = prediction.astype(bool), truth.astype(bool)
    tp = int((pred & gt).sum())
    predicted, actual = int(pred.sum()), int(gt.sum())
    union = predicted + actual - tp
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return RadarMetricSet(
        iou=round(tp / union, 4) if union else 0.0,
        f1_score=round(f1, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        dice_loss=round(1 - f1, 4),
        latency_ms=round(latency_ms, 1),
    )


def _segment(model: object | None, normalized: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    probability = _predict(model, normalized) if model is not None else _fallback_probability(normalized)
    return probability, (probability >= threshold).astype(int)


def _mean_scores(scored: list[FrameEval]) -> dict:
    """Mean precision / recall / F1 / IoU over annotated frames (None when no frame is annotated)."""
    def mean(key: str) -> float | None:
        return round(float(np.mean([getattr(frame, key) for frame in scored])), 4) if scored else None
    return {"mean_iou": mean("iou"), "mean_f1": mean("f1_score"), "mean_precision": mean("precision"), "mean_recall": mean("recall")}


def _batch_evaluate(data: bytes, record: dict, sequences: list[str], model: object | None, threshold: float, include_masks: bool) -> tuple[list[SequenceEval], list[int]]:
    results: list[SequenceEval] = []
    display = [0, 0]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        annotations = json.loads(archive.read(record["annotation_path"]).decode("utf-8")) if record.get("annotation_path") else {}
        for name in sequences:
            frames: list[FrameEval] = []
            for ref in record["index"][name]:
                array = _clean_2d(np.load(io.BytesIO(archive.read(ref["path"])), allow_pickle=False))
                normalized, _, _ = _normalize(array)
                probability, prediction = _segment(model, normalized, threshold)
                frame_annotations = annotations.get(name, {}).get(ref["frame"], {}) if isinstance(annotations, dict) else {}
                truth = _instances_mask(array.shape, frame_annotations)[0] if isinstance(frame_annotations, dict) and frame_annotations else None
                has_truth = truth is not None and bool(truth.any())
                metrics = _metrics(prediction, truth, 0.0) if has_truth else None
                rows, cols = _display_shape(array.shape)
                display = [rows, cols]
                frames.append(FrameEval(
                    frame=ref["frame"],
                    has_truth=has_truth,
                    iou=metrics.iou if metrics else None,
                    f1_score=metrics.f1_score if metrics else None,
                    precision=metrics.precision if metrics else None,
                    recall=metrics.recall if metrics else None,
                    components=len(_components(prediction, probability)),
                    prediction_mask=_block_reduce(prediction, rows, cols, "max").astype(int).tolist() if include_masks else None,
                ))
            scored = [frame for frame in frames if frame.iou is not None]
            means = _mean_scores(scored)
            results.append(SequenceEval(name=name, evaluated_frames=len(scored), total_frames=len(frames), frames=frames, **means))
    return results, display


# ---------- routes ----------

@router.post("/carrada/datasets", response_model=CarradaDataset)
async def upload_dataset(file: UploadFile = File(...)) -> CarradaDataset:
    data = await file.read()
    if len(data) > MAX_DATASET_BYTES:
        raise HTTPException(status_code=413, detail="Dataset zips are limited to 50 MB; zip a few sequences or frames of the extracted folder")
    index, annotation_path = await run_in_threadpool(_index_zip, data)
    dataset_id = str(uuid.uuid4())
    stored = await _store_object(f"{APP_NAME}/datasets/{dataset_id}.zip", data, "application/zip")
    record = {
        "id": dataset_id,
        "original_filename": file.filename or "carrada.zip",
        "size_bytes": int(stored.get("size", len(data))),
        "storage_path": stored["path"],
        "annotation_path": annotation_path,
        "index": index,
        "created_at": _now(),
        "is_deleted": False,
    }
    await db.carrada_datasets.insert_one(record.copy())
    _cache_put(_zip_cache, dataset_id, data, 2)
    return _dataset_model(record)


@router.get("/carrada/datasets", response_model=list[CarradaDatasetSummary])
async def list_datasets() -> list[CarradaDatasetSummary]:
    records = await db.carrada_datasets.find({"is_deleted": False}).sort("created_at", DESCENDING).to_list(20)
    summaries = []
    for record in records:
        full = _dataset_model(record)
        summaries.append(CarradaDatasetSummary(**full.model_dump(exclude={"sequences"})))
    return summaries


@router.get("/carrada/datasets/{dataset_id}", response_model=CarradaDataset)
async def get_dataset(dataset_id: str) -> CarradaDataset:
    return _dataset_model(await _dataset_record(dataset_id))


@router.get("/carrada/datasets/{dataset_id}/frames/{sequence}/{frame}", response_model=CarradaFrame)
async def get_frame(dataset_id: str, sequence: str, frame: str) -> CarradaFrame:
    record = await _dataset_record(dataset_id)
    data = await _dataset_bytes(record)
    array, mask, instances = await run_in_threadpool(_read_frame, data, record, sequence, frame)
    normalized, low, high = _normalize(array)
    rows, cols = _display_shape(array.shape)
    display_mask = _block_reduce(mask, rows, cols, "max").astype(int) if mask is not None else np.zeros((rows, cols), dtype=int)
    return CarradaFrame(
        dataset_id=dataset_id,
        sequence=sequence,
        frame=frame,
        source_shape=[int(array.shape[0]), int(array.shape[1])],
        display_shape=[rows, cols],
        range_angle=np.round(_block_reduce(normalized, rows, cols, "mean"), 3).tolist(),
        mask=display_mask.tolist(),
        mask_coverage=round(float(mask.mean()), 4) if mask is not None else 0.0,
        normalization=f"min-max · source [{low:.3f}, {high:.3f}]",
        instances=instances,
    )


@router.post("/checkpoints", response_model=ModelCheckpoint)
async def upload_checkpoint(file: UploadFile = File(...)) -> ModelCheckpoint:
    filename = file.filename or "checkpoint.pt"
    if not filename.lower().endswith((".pt", ".pth")):
        raise HTTPException(status_code=415, detail="Upload a .pt or .pth checkpoint")
    data = await file.read()
    if len(data) > MAX_CHECKPOINT_BYTES:
        raise HTTPException(status_code=413, detail="Checkpoints are limited to 50 MB")
    model, fmt, base = await run_in_threadpool(_load_checkpoint, data)
    parameter_count = await run_in_threadpool(_validate_model, model)
    checkpoint_id = str(uuid.uuid4())
    stored = await _store_object(f"{APP_NAME}/checkpoints/{checkpoint_id}.pt", data, "application/octet-stream")
    note = f"RadarUNet state_dict (base={base}) loaded with strict key matching" if fmt == "state_dict" else "TorchScript model loaded; verified 1→1 channel output"
    record = {
        "id": checkpoint_id,
        "original_filename": filename,
        "size_bytes": int(stored.get("size", len(data))),
        "storage_path": stored["path"],
        "format": fmt,
        "base_channels": base,
        "parameter_count": parameter_count,
        "note": note,
        "created_at": _now(),
        "is_deleted": False,
    }
    await db.radar_checkpoints.insert_one(record.copy())
    _cache_put(_model_cache, checkpoint_id, model, 3)
    return _checkpoint_model(record)


@router.get("/checkpoints", response_model=list[ModelCheckpoint])
async def list_checkpoints() -> list[ModelCheckpoint]:
    records = await db.radar_checkpoints.find({"is_deleted": False}).sort("created_at", DESCENDING).to_list(20)
    return [_checkpoint_model(record) for record in records]


@router.post("/inference", response_model=InferenceResult)
async def run_inference(request: InferenceRequest, background: BackgroundTasks) -> InferenceResult:
    notes: list[str] = []
    if request.dataset_id:
        if not request.sequence or not request.frame:
            raise HTTPException(status_code=422, detail="sequence and frame are required with dataset_id")
        record = await _dataset_record(request.dataset_id)
        data = await _dataset_bytes(record)
        array, truth, _ = await run_in_threadpool(_read_frame, data, record, request.sequence, request.frame)
        source_label = f"{request.sequence} / frame {request.frame}"
    elif request.radar_file_id:
        radar = await db.radar_imports.find_one({"id": request.radar_file_id, "kind": "radar", "is_deleted": False})
        if not radar:
            raise HTTPException(status_code=404, detail="Radar import not found")
        array = _clean_2d(_as_2d_array(_load_payload(await _fetch_object(radar["storage_path"]), radar["original_filename"])))
        truth = None
        if request.annotation_file_id:
            annotation = await db.radar_imports.find_one({"id": request.annotation_file_id, "kind": "annotation", "is_deleted": False})
            if not annotation:
                raise HTTPException(status_code=404, detail="Annotation import not found")
            payload = _load_payload(await _fetch_object(annotation["storage_path"]), annotation["original_filename"])
            truth = _mask_from_payload(payload, array.shape[0], array.shape[1])
        source_label = radar["original_filename"]
    else:
        raise HTTPException(status_code=422, detail="Provide dataset_id + sequence + frame, or radar_file_id")

    normalized, low, high = _normalize(array)
    notes.append(f"Min-max normalized source [{low:.3f}, {high:.3f}] at full {array.shape[0]}×{array.shape[1]} resolution")
    checkpoint_filename = None
    model = None
    if request.checkpoint_id:
        checkpoint = await db.radar_checkpoints.find_one({"id": request.checkpoint_id, "is_deleted": False})
        if not checkpoint:
            raise HTTPException(status_code=404, detail="Checkpoint not found")
        model = await _cached_model(checkpoint)
        checkpoint_filename = checkpoint["original_filename"]
    started = time.perf_counter()
    try:
        probability, prediction = await run_in_threadpool(_segment, model, normalized, request.threshold)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Checkpoint failed on this frame: {str(exc)[:300]}") from exc
    mode = "checkpoint" if model is not None else "educational_fallback"
    if model is not None:
        notes.append(f"U-Net forward pass with {checkpoint_filename} (sigmoid probabilities)")
    else:
        notes.append("EDUCATIONAL FALLBACK: no checkpoint selected, so a contrast rule stands in for the U-Net. Upload a trained .pt/.pth for real inference.")
    latency_ms = (time.perf_counter() - started) * 1000
    components = _components(prediction, probability)
    notes.append(f"{len(components)} connected component(s) at threshold {request.threshold:.2f}; range/azimuth are approximate (0.2 m bins, ±90° span)")
    metrics = _metrics(prediction, truth, latency_ms) if truth is not None and truth.any() else None
    if truth is not None and not truth.any():
        notes.append("Ground truth has no vehicle pixels for this frame, so overlap metrics are not reported")

    summary = {"mode": mode, "checkpoint_filename": checkpoint_filename, "source_label": source_label, "threshold": request.threshold, "mean_iou": metrics.iou if metrics else None, "mean_f1": metrics.f1_score if metrics else None, "mean_precision": metrics.precision if metrics else None, "mean_recall": metrics.recall if metrics else None, "frames_evaluated": 1 if metrics else 0}
    experiment_id = await github_log.create_entry("inference", summary, request.log)
    background.add_task(github_log.commit_entry, experiment_id, {**summary, "kind": "inference", "source_shape": list(array.shape), "metrics": metrics.model_dump() if metrics else None, "components": [c.model_dump() for c in components], "latency_ms": round(latency_ms, 1), "dataset_id": request.dataset_id, "sequence": request.sequence, "frame": request.frame, "radar_file_id": request.radar_file_id})
    rows, cols = _display_shape(array.shape)
    return InferenceResult(
        experiment_id=experiment_id,
        mode=mode,
        source_label=source_label,
        checkpoint_filename=checkpoint_filename,
        source_shape=[int(array.shape[0]), int(array.shape[1])],
        display_shape=[rows, cols],
        range_angle=np.round(_block_reduce(normalized, rows, cols, "mean"), 3).tolist(),
        probability=np.round(_block_reduce(probability, rows, cols, "max"), 3).tolist(),
        prediction_mask=_block_reduce(prediction, rows, cols, "max").astype(int).tolist(),
        ground_truth_mask=_block_reduce(truth, rows, cols, "max").astype(int).tolist() if truth is not None else None,
        metrics=metrics,
        components=components,
        threshold=request.threshold,
        latency_ms=round(latency_ms, 1),
        notes=notes,
    )


@router.post("/batch-eval", response_model=BatchEvalResult)
async def batch_eval(request: BatchEvalRequest, background: BackgroundTasks) -> BatchEvalResult:
    record = await _dataset_record(request.dataset_id)
    if not record.get("annotation_path"):
        raise HTTPException(status_code=422, detail="This archive has no annotations_frame_oriented.json, so IoU/F1 cannot be computed")
    sequences = [request.sequence] if request.sequence else list(record["index"].keys())
    if request.sequence and request.sequence not in record["index"]:
        raise HTTPException(status_code=404, detail="Sequence not found in dataset")
    if sum(len(record["index"][name]) for name in sequences) > 400:
        raise HTTPException(status_code=413, detail="Batch evaluation is limited to 400 frames per run; pick one sequence")
    model, checkpoint_filename = None, None
    if request.checkpoint_id:
        checkpoint = await db.radar_checkpoints.find_one({"id": request.checkpoint_id, "is_deleted": False})
        if not checkpoint:
            raise HTTPException(status_code=404, detail="Checkpoint not found")
        model = await _cached_model(checkpoint)
        checkpoint_filename = checkpoint["original_filename"]
    data = await _dataset_bytes(record)
    started = time.perf_counter()
    try:
        results, display = await run_in_threadpool(_batch_evaluate, data, record, sequences, model, request.threshold, request.include_masks)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Batch evaluation failed: {str(exc)[:300]}") from exc
    latency_ms = (time.perf_counter() - started) * 1000
    scored = [frame for seq in results for frame in seq.frames if frame.iou is not None]
    overall = _mean_scores(scored)
    overall_iou, overall_f1 = overall["mean_iou"], overall["mean_f1"]
    mode = "checkpoint" if model is not None else "educational_fallback"
    source_label = f"{record['original_filename']} / {request.sequence or 'all sequences'}"
    summary = {"mode": mode, "checkpoint_filename": checkpoint_filename, "source_label": source_label, "threshold": request.threshold, "frames_evaluated": len(scored), **overall}
    experiment_id = await github_log.create_entry("batch", summary, request.log)
    background.add_task(github_log.commit_entry, experiment_id, {**summary, "kind": "batch", "dataset_id": request.dataset_id, "latency_ms": round(latency_ms, 1), "sequences": [seq.model_dump(exclude={"frames": {"__all__": {"prediction_mask"}}}) for seq in results]})
    return BatchEvalResult(dataset_id=request.dataset_id, mode=mode, checkpoint_filename=checkpoint_filename, threshold=request.threshold, display_shape=display, sequences=results, overall_mean_iou=overall_iou, overall_mean_f1=overall_f1, overall_mean_precision=overall["mean_precision"], overall_mean_recall=overall["mean_recall"], latency_ms=round(latency_ms, 1), experiment_id=experiment_id)


@router.get("/experiments", response_model=list[ExperimentLogEntry])
async def list_experiments() -> list[ExperimentLogEntry]:
    records = await db.experiment_logs.find({}).sort("created_at", DESCENDING).to_list(50)
    return [ExperimentLogEntry(**{key: value for key, value in record.items() if key != "_id"}) for record in records]
