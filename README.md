# RADAR-UNET · FMCW Vehicle Detection Demo

This project is a focused web demonstration of radar-only vehicle segmentation for ADAS research. It uses a small synthetic dataset shaped like CARRADA Range–Angle tensors, so the preview works without downloads, accounts, or external services.

## What it demonstrates

- **Preprocessing:** Range FFT and Angle FFT are represented as a compact 64 × 32 Range–Angle frame.
- **Segmentation:** A deterministic educational simulator produces ground-truth and predicted vehicle masks with adjustable noise and confidence threshold.
- **Evaluation:** Precision, recall, F1-score, IoU and Dice loss are calculated from the masks.
- **Localization:** Connected target metadata is shown as approximate range, azimuth, SNR and confidence.
- **Reproduction:** The documentation panel includes the CARRADA workflow and a downloadable minimal BCE + Dice PyTorch baseline.
- **Real-data import:** The Import data panel accepts small `.npy`, `.npz`, `.csv`, `.txt`, or `.json` arrays and masks, stores originals in managed object storage, and builds a normalized preview. URL fetching is restricted to official CARRADA/GitHub hosts.

## Research context

Automotive FMCW radar is robust to darkness, rain and partial occlusion, but its low angular resolution and multipath reflections make interpretation difficult. Range–Angle representations make the spatial structure visible to a convolutional model. U-Net is a useful baseline because its skip connections preserve fine target boundaries while the encoder learns contextual features.

For a real experiment, replace the bundled scene generator with CARRADA arrays and annotations, implement the full U-Net, split sequences by scene, and report metrics on a held-out test set.

## Run locally

```bash
cd backend && uvicorn server:app --reload --port 8001
cd frontend && yarn dev
```

The browser calls the relative `/api/radar/*` endpoints through the Vite proxy. No keys or third-party accounts are required.

## Importing real CARRADA data

The complete official CARRADA archive is approximately 23 GB compressed, so the preview intentionally does not download it automatically. Download a small extracted Range–Angle frame and matching annotation file from the official release, then use **Import real data**. The importer supports 2D numeric arrays and annotation masks/coordinate JSON, caps each file at 20 MB, and reports the source shape, normalization range, and foreground coverage before display.

## Browsing an extracted CARRADA folder

1. Download `Carrada.tar.gz` from the [official release](https://arthurouaknine.github.io/codeanddata/carrada) and extract it.
2. Zip a subset of it, up to 50 MB. Keep the official layout:
   ```
   Carrada/annotations_frame_oriented.json
   Carrada/<sequence>/range_angle_numpy/<frame>.npy
   ```
   For example: `cd /path/to && zip -r carrada_subset.zip Carrada/annotations_frame_oriented.json Carrada/2019-09-16-12-52-12/range_angle_numpy`
3. Open **CARRADA browser**, upload the zip, then pick a sequence and step through frames. Use prev/next, the slider, or the frame chips; green chips mark annotated frames. Each frame shows its Range–Angle matrix and its dense annotation mask. The mask is built from annotated points dilated by under 3 bins, the same rule as the official `AnnotationGenerator`.

## How each stage of the abstract is implemented

| Stage | Where |
|---|---|
| Radar data preprocessing | `backend/routers/carrada.py` `_clean_2d`, `_normalize` · notebook §1 `normalize()` |
| Ground-truth annotation extraction | `_instances_mask` (official dense-mask rule) · notebook §1 `dense_mask()` |
| Model training (Python, PyTorch, Google Colab) | `training/radar_unet_carrada.ipynb` (Colab) / `training/radar_unet_carrada.py` · `train()` with a sequence-level train/validation split |
| BCE + Dice loss for class imbalance | `backend/lib/radar_unet.py` `dice_bce_loss` |
| Vehicle-region segmentation | `_predict`, `_segment` · notebook §3 `segment()` |
| Precision, recall, F1-score, IoU | `_metrics`, `_mean_scores` (batch evaluation, Metrics tab) · notebook §3 `evaluate()` |
| Localization | `_components` (8-connected) · notebook §4 `localize()` |

Training check: `python training/radar_unet_carrada.py --root <Carrada> --epochs 40 --base 8 --val-sequences <seq>`, run on the synthetic fixture, scored P 0.992 / R 0.874 / F1 0.929 / IoU 0.867 on the held-out sequence. The app reports identical numbers for that checkpoint.

## Real U-Net inference with your checkpoint

No trained CARRADA checkpoint is shipped. Train one with the Colab notebook (`training/radar_unet_carrada.ipynb`, or **Colab & documentation → Colab notebook**). It contains the exact `RadarUNet` the app loads, the CARRADA loader, BCE + Dice training, held-out evaluation and localization, and it saves `radar_unet_carrada.pt`.

Upload that file, or any TorchScript model mapping `(N,1,H,W) → (N,1,H,W)`, in the **U-Net checkpoint** panel. The app validates it on upload. When you run a frame, it normalizes the frame, runs the forward pass and sigmoid, thresholds the mask, extracts connected components, and reports IoU / F1 / precision / recall / Dice against the annotation.

With no checkpoint selected, a clearly labelled **educational fallback** (a contrast rule) runs instead.

`tests/fixtures/make_carrada_fixtures.py` builds a synthetic zip in the official layout and a small checkpoint trained on synthetic blobs. Use them to try the flow end to end; they are not real CARRADA data.
## Batch evaluation, overlays, playback and the experiment log

- **Overlays:** toggle the dense mask, sparse points, annotation boxes and the predicted mask on each CARRADA frame.
- **Batch evaluation:** run the selected checkpoint over a whole sequence, or all sequences. You get mean IoU and F1 per sequence (averaged over annotated frames), plus a per-frame IoU bar chart; click a bar to jump to that frame.
- **Playback:** play a sequence like a radar video at 1–8 fps with the predicted mask overlaid.
- **Experiment log:** every inference and batch run is committed automatically as JSON to `experiments/` in the GitHub repo set by `GITHUB_REPO`. The log in the app links each commit and compares checkpoints by their best mean IoU / F1.
