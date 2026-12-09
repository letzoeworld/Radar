# RADAR-UNET Spec

## Purpose
A simple, self-contained research dashboard for vehicle detection from FMCW automotive radar Range–Angle data (CARRADA). It ships with synthetic demo scenes, imports real CARRADA folders, and runs a trained U-Net checkpoint when the user provides one.

## Auth
None. No sign-in, no roles; every visitor of the deployed app can see the uploaded datasets and checkpoints.

## Tabs (single page `/`)
1. **Interactive radar lab**: 5 bundled synthetic scenes (`/api/radar/scenes`, `/api/radar/process`). Uses a deterministic signal simulator. EDUCATIONAL, not a trained model.
2. **Model & architecture**, **Performance metrics**, **Colab & documentation**: static docs, illustrative benchmark values, and the Colab download (`/api/radar/export-colab`). The download is the real `backend/lib/radar_unet.py` source plus the training loop in `backend/lib/colab_training.py`.
3. **CARRADA browser**: checkpoint panel, then zip upload → sequence select → frame prev/next/slider/chips → frame preview (RA matrix + dense annotation mask + instance badges) → run inference.
4. **Import real data**: checkpoint panel plus single-file import (radar array + optional annotation) → preview and inference.

## Data model (Mongo, string uuid `id`)
- `radar_imports`: single uploaded arrays/annotations (`kind` radar|annotation, shape, min/max, `storage_path`).
- `carrada_datasets`: uploaded zip of the extracted Carrada folder; `index` = {sequence: [{frame, path, instance_count}]}, `annotation_path`, `storage_path`.
- `radar_checkpoints`: `.pt/.pth` uploads; `format` state_dict|torchscript, `base_channels`, `parameter_count`, `storage_path`.
- File bytes live in Emergent Object Storage under `radar-unet/...` (imports, datasets, checkpoints). Records soft-delete with `is_deleted`.

## CARRADA layout handled
`Carrada/annotations_frame_oriented.json` and `Carrada/<sequence>/range_angle_numpy/<frame>.npy` (any `range_angle*` dir; `range_angle_numpy` preferred). Annotations are `[seq][frame][instance]["range_angle"]["dense"|"sparse"|"box"]` as `[range_bin, angle_bin]` points. The dense mask is the set of points dilated by radius < 3 bins, the same rule as the official `AnnotationGenerator.get_mask`. Limits: 50 MB zip, 600 MB uncompressed, 150 MB annotations JSON.

## Inference (`POST /api/radar/inference`)
- Source is either `dataset_id + sequence + frame` or `radar_file_id (+ annotation_file_id)`.
- With `checkpoint_id`, `mode=checkpoint`: min-max normalize at full resolution, pad to a multiple of 8, run the U-Net forward pass, apply sigmoid and the threshold, find 8-connected components (area ≥ 3), and compute IoU/F1/precision/recall/Dice against ground truth if it has vehicle pixels.
- Without a checkpoint, `mode=educational_fallback`: a z-score contrast rule, clearly labelled in the UI.
- Checkpoints: TorchScript (any 1→1 channel model) or a weights-only `state_dict` for `RadarUNet` (`base` inferred from `enc1.block.0.weight`; loaded with strict keys). They are validated on upload with a 32×32 forward pass. Invalid files return 422.
- Displays are block-downsampled to ≤128×128 (mean for power, max for masks). Range/azimuth values are approximate (0.2 m bins, ±90° span).

## Test fixtures (`/app/tests/fixtures`, regenerate with `make_carrada_fixtures.py`)
- `carrada_layout_sample.zip`: SYNTHETIC frames in the official layout. 2 sequences: `2019-09-16-12-52-12` (frames 000100–000130, 4 frames) and `2020-02-28-13-09-58` (000100–000120, 3 frames; 000120 has no instances). Frames are 256×256.
- `radar_unet_synthetic.pt` (state_dict, base 8) and `radar_unet_synthetic_ts.pt` (TorchScript): trained briefly on synthetic blobs. On seq 1 frame 000100: IoU ≈ 0.64, 2 components.
- `not_a_checkpoint.pt`: rejected with 422.

## Runtime
PyTorch CPU `torch==2.15.0+cpu` (requirements uses the PyTorch CPU extra index).
