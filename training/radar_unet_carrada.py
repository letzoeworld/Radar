"""RADAR-UNET architecture shared by the web app inference route and the downloadable Colab script.

A checkpoint trained with this exact module (state_dict) loads in the web app. TorchScript exports of
any 1-channel-in / 1-channel-out segmentation network load as well.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class RadarUNet(nn.Module):
    """3-level U-Net: input (N, 1, H, W) Range-Angle power -> (N, 1, H, W) vehicle logits."""

    def __init__(self, base: int = 16):
        super().__init__()
        self.enc1 = DoubleConv(1, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.bottleneck = nn.Sequential(DoubleConv(base * 4, base * 8), nn.Dropout2d(0.2))
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def dice_bce_loss(logits, target, smooth: float = 1.0):
    """Binary cross-entropy + Dice loss to counter vehicle/background pixel imbalance."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dice = 1 - (2 * (probs * target).sum() + smooth) / (probs.sum() + target.sum() + smooth)
    return bce + dice


# %% [markdown]
# ## 1. Data: radar preprocessing + ground-truth annotation extraction
# CARRADA layout: `Carrada/annotations_frame_oriented.json` and `Carrada/<sequence>/range_angle_numpy/<frame>.npy`.
# Each frame is min-max normalized. Vehicle masks come from the `range_angle.dense` points, dilated so that
# every pixel within distance < 3 bins counts as vehicle (the official AnnotationGenerator rule).

# %%
import argparse
import glob
import json
import os
import random
import time

import numpy as np
from torch.utils.data import DataLoader, Dataset

DENSE_RADIUS = 3


def normalize(array):
    array = np.nan_to_num(np.asarray(array, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    low, high = float(array.min()), float(array.max())
    return (array - low) / (high - low) if high > low else np.zeros_like(array)


def dense_mask(shape, frame_annotations):
    mask = np.zeros(shape, dtype=bool)
    offsets = [(dr, dc) for dr in range(-DENSE_RADIUS, DENSE_RADIUS + 1) for dc in range(-DENSE_RADIUS, DENSE_RADIUS + 1) if dr * dr + dc * dc < DENSE_RADIUS * DENSE_RADIUS]
    for instance in frame_annotations.values():
        range_angle = instance.get("range_angle") or {}
        for row, col in (range_angle.get("dense") or range_angle.get("sparse") or []):
            for dr, dc in offsets:
                rr, cc = int(row) + dr, int(col) + dc
                if 0 <= rr < shape[0] and 0 <= cc < shape[1]:
                    mask[rr, cc] = True
    return mask.astype(np.float32)


class CarradaRangeAngle(Dataset):
    def __init__(self, root, sequences):
        with open(os.path.join(root, "annotations_frame_oriented.json")) as handle:
            self.annotations = json.load(handle)
        self.items = []
        for sequence in sequences:
            for path in sorted(glob.glob(os.path.join(root, sequence, "range_angle_numpy", "*.npy"))):
                self.items.append((sequence, os.path.basename(path)[:-4], path))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        sequence, frame, path = self.items[index]
        array = np.load(path, allow_pickle=False)
        while array.ndim > 2 and array.shape[0] == 1:
            array = array[0]
        image = normalize(array)
        mask = dense_mask(image.shape, self.annotations.get(sequence, {}).get(frame, {}))
        return torch.from_numpy(image)[None], torch.from_numpy(mask)[None]


def split_sequences(root, val_sequences=None, val_fraction=0.25, seed=0):
    """Split by SEQUENCE (not frame) so validation scenes are never seen in training."""
    sequences = sorted(name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name, "range_angle_numpy")))
    if not sequences:
        raise SystemExit(f"No <sequence>/range_angle_numpy folders under {root}")
    if val_sequences:
        val = [name for name in sequences if name in val_sequences]
    else:
        shuffled = sequences[:]
        random.Random(seed).shuffle(shuffled)
        val = sorted(shuffled[: max(1, round(len(sequences) * val_fraction))]) if len(sequences) > 1 else []
    train = [name for name in sequences if name not in val] or sequences
    return train, val


def pad_to_multiple(batch, multiple=8):
    rows, cols = batch.shape[-2:]
    return torch.nn.functional.pad(batch, (0, (-cols) % multiple, 0, (-rows) % multiple)), rows, cols


# %% [markdown]
# ## 2. Model training: U-Net with combined Binary Cross-Entropy + Dice loss
# BCE scores every pixel; Dice loss rewards overlap with the few vehicle pixels, which counters the
# heavy vehicle/background class imbalance of radar frames.

# %%
def train(root, train_sequences, epochs=20, batch_size=8, lr=1e-3, base=16, device=None, seed=0):
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(CarradaRangeAngle(root, train_sequences), batch_size=batch_size, shuffle=True, num_workers=2 if device == "cuda" else 0)
    model = RadarUNet(base=base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    print(f"training on {len(loader.dataset)} frames from {len(train_sequences)} sequence(s) · device {device}")
    for epoch in range(epochs):
        model.train()
        total, started = 0.0, time.time()
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            padded, rows, cols = pad_to_multiple(images)
            optimizer.zero_grad()
            loss = dice_bce_loss(model(padded)[..., :rows, :cols], masks)
            loss.backward()
            optimizer.step()
            total += loss.item() * images.size(0)
        print(f"epoch {epoch + 1}/{epochs} · BCE+Dice loss {total / len(loader.dataset):.4f} · {time.time() - started:.1f}s")
    return model.cpu().eval()


# %% [markdown]
# ## 3. Segmentation + evaluation: precision, recall, F1-score and IoU
# Pixel-level scores per frame, averaged over annotated frames, reported per sequence and overall.

# %%
def frame_scores(prediction, truth):
    tp = float((prediction & truth).sum())
    predicted, actual = float(prediction.sum()), float(truth.sum())
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = predicted + actual - tp
    return {"precision": precision, "recall": recall, "f1": f1, "iou": tp / union if union else 0.0}


@torch.no_grad()
def segment(model, image, threshold=0.5):
    padded, rows, cols = pad_to_multiple(torch.from_numpy(image)[None, None])
    probability = torch.sigmoid(model(padded))[0, 0, :rows, :cols].numpy()
    return probability, probability >= threshold


def evaluate(model, root, sequences, threshold=0.5):
    dataset = CarradaRangeAngle(root, sequences)
    per_sequence = {}
    for index, (sequence, frame, _) in enumerate(dataset.items):
        image, mask = dataset[index]
        truth = mask[0].numpy() > 0
        if not truth.any():
            continue  # frames without annotated vehicles do not have defined overlap scores
        _, prediction = segment(model, image[0].numpy(), threshold)
        per_sequence.setdefault(sequence, []).append(frame_scores(prediction, truth))
    report = {}
    for sequence, scores in per_sequence.items():
        report[sequence] = {key: float(np.mean([s[key] for s in scores])) for key in ("precision", "recall", "f1", "iou")}
        report[sequence]["frames"] = len(scores)
    all_scores = [s for scores in per_sequence.values() for s in scores]
    if all_scores:
        report["overall"] = {key: float(np.mean([s[key] for s in all_scores])) for key in ("precision", "recall", "f1", "iou")}
        report["overall"]["frames"] = len(all_scores)
    for name, row in report.items():
        print(f"{name:>24} · P {row['precision']:.3f} · R {row['recall']:.3f} · F1 {row['f1']:.3f} · IoU {row['iou']:.3f} · {row['frames']} frames")
    return report


# %% [markdown]
# ## 4. Localization: connected components -> approximate vehicle positions
# Each 8-connected region of the predicted mask is one detected vehicle; its centroid gives range and
# azimuth bins (CARRADA: ~0.2 m per range bin, angle bins spanning roughly ±90°).

# %%
def localize(prediction, min_area=3, range_resolution_m=0.2):
    rows, cols = prediction.shape
    seen = np.zeros_like(prediction, dtype=bool)
    vehicles = []
    for r in range(rows):
        for c in range(cols):
            if not prediction[r, c] or seen[r, c]:
                continue
            stack, cells = [(r, c)], []
            seen[r, c] = True
            while stack:
                cr, cc = stack.pop()
                cells.append((cr, cc))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and prediction[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            stack.append((nr, nc))
            if len(cells) >= min_area:
                ys, xs = np.array(cells).T
                vehicles.append({"range_bin": float(ys.mean()), "angle_bin": float(xs.mean()), "area": len(cells), "approx_range_m": float(ys.mean()) * range_resolution_m * (256 / rows), "approx_azimuth_deg": float(xs.mean()) / max(cols - 1, 1) * 180 - 90})
    return sorted(vehicles, key=lambda vehicle: -vehicle["area"])


# %% [markdown]
# ## 5. Run: train, evaluate on held-out sequences, localize, save the checkpoint
# In Colab: upload/extract CARRADA (or a subset) to `/content/Carrada`, then run this cell.
# Upload the saved `radar_unet_carrada.pt` in the web app's U-Net checkpoint panel.

# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate RadarUNet on CARRADA Range-Angle frames")
    parser.add_argument("--root", default="/content/Carrada", help="folder containing annotations_frame_oriented.json")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=16, help="U-Net width (16 = default RadarUNet)")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--val-sequences", nargs="*", default=None, help="explicit validation sequences")
    parser.add_argument("--out", default="radar_unet_carrada.pt")
    args = parser.parse_args(argv)

    train_sequences, val_sequences = split_sequences(args.root, args.val_sequences)
    print("train sequences:", train_sequences)
    print("validation sequences:", val_sequences or "(none, single sequence: evaluating on training data)")
    model = train(args.root, train_sequences, args.epochs, args.batch_size, args.lr, args.base)
    torch.save(model.state_dict(), args.out)
    print(f"saved {args.out}")
    report = evaluate(model, args.root, val_sequences or train_sequences, args.threshold)
    with open(os.path.splitext(args.out)[0] + "_metrics.json", "w") as handle:
        json.dump({"threshold": args.threshold, "train_sequences": train_sequences, "val_sequences": val_sequences, "metrics": report}, handle, indent=2)
    sample = CarradaRangeAngle(args.root, val_sequences or train_sequences)
    if len(sample):
        _, prediction = segment(model, sample[0][0][0].numpy(), args.threshold)
        print("localized vehicles in first evaluation frame:", localize(prediction)[:5])
    return model, report


if __name__ == "__main__":
    import sys

    main([] if "ipykernel" in sys.modules else None)  # in Colab, edit the defaults above or call main([...])
