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

## Batch evaluation, overlays, playback, experiment log
- `POST /api/radar/batch-eval {dataset_id, sequence|null, checkpoint_id|null, threshold, include_masks, log}` runs the U-Net (or the fallback) on every frame of one sequence, or of all sequences (≤400 frames). It returns per-frame IoU/F1/precision/recall/components, display-res prediction masks, a per-sequence `mean_iou`/`mean_f1` over annotated frames only, and an overall mean. It needs the annotations JSON (otherwise 422); an unknown sequence returns 404.
- The frame API returns per-instance `sparse` points and `annotated_box` (from `range_angle.box`). The browser has Dense / Sparse / Boxes / Predicted overlay toggles on the spectrum canvas.
- Playback: Play / Pause with 1/2/4/8 fps, looping. Pressing Play with the Predicted overlay on and no batch result for the sequence starts one batch eval, so the predicted mask plays along. The next frame is prefetched.
- Experiment log: every `/inference` and `/batch-eval` call with `log=true` (always true from the UI) creates a Mongo `experiment_logs` entry. A background task then commits `experiments/<UTC>_<kind>_<checkpoint>_<id8>.json` to `GITHUB_REPO` (letzoeworld/Radar, public) through the GitHub connector (`GITHUB_CONNECTION_ID` in backend/.env, token from connectors access-token with `EMERGENT_LLM_KEY`). Status is pending → committed (with `commit_url`) or failed (with `error`); `log=false` gives `disabled`. `GET /api/radar/experiments` lists the 50 latest. The UI compares checkpoints by best mean IoU/F1 over batch runs.
- Tests: pass `"log": false` on API calls so they don't commit to the user's public repo.

## Abstract coverage (each stage → code)
- Preprocessing: `routers/carrada.py` `_clean_2d`/`_normalize` (min-max, NaN cleanup, pad to ×8). Annotation extraction: `_instances_mask` (dense points dilated < 3 bins).
- Training (Python, PyTorch, Google Colab): `training/radar_unet_carrada.ipynb` and `.py`, generated by `python -m lib.colab_notebook` from `lib/radar_unet.py` + `lib/colab_training.py`, also served at `GET /api/radar/export-notebook` and `/export-colab`. Split by sequence; loss `dice_bce_loss` (BCE + Dice); `evaluate()` prints precision/recall/F1/IoU per held-out sequence and writes `*_metrics.json`; `localize()` gives connected components.
- Segmentation: `_predict`/`_segment`. Evaluation: `_metrics`, `_mean_scores`. Batch eval and log entries carry mean precision, recall, F1 and IoU. Localization: `_components`.
- `GET /api/radar/metrics` returns `EvaluationSummary` from the latest batch experiment (`available=false` when none). There are no hard-coded benchmark numbers anymore; the Lab shows "—" until a frame is run.
- Verified: the pipeline trained base-8 on seq 2019-09-16-12-52-12 for 40 epochs on CPU (2 min). Held-out seq 2020-02-28-13-09-58 scored P 0.992 · R 0.874 · F1 0.929 · IoU 0.867, and the app's batch eval with that checkpoint gives identical numbers. The checkpoint and metrics are in `tests/fixtures/radar_unet_pipeline_trained*.{pt,json}`.

## Test fixtures (`/app/tests/fixtures`, regenerate with `make_carrada_fixtures.py`)
- `carrada_layout_sample.zip`: SYNTHETIC frames in the official layout. 2 sequences: `2019-09-16-12-52-12` (frames 000100–000130, 4 frames) and `2020-02-28-13-09-58` (000100–000120, 3 frames; 000120 has no instances). Frames are 256×256.
- `radar_unet_synthetic.pt` (state_dict, base 8) and `radar_unet_synthetic_ts.pt` (TorchScript): trained briefly on synthetic blobs. On seq 1 frame 000100: IoU ≈ 0.64, 2 components. Batch: seq 2019-09-16-12-52-12 mean IoU 0.635 / F1 0.777 (4/4 annotated); seq 2020-02-28-13-09-58 mean IoU 0.631 (2/3 annotated, frame 000120 has no instances).
- `not_a_checkpoint.pt`: rejected with 422.

## Runtime
PyTorch CPU `torch==2.15.0+cpu` (requirements uses the PyTorch CPU extra index).
