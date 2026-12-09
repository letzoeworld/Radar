"""Build test fixtures for the CARRADA browser and checkpoint inference.

Outputs (in this folder):
  carrada_layout_sample.zip   synthetic frames in the OFFICIAL CARRADA folder layout (not real CARRADA data)
  radar_unet_synthetic.pt     RadarUNet(base=8) state_dict trained briefly on synthetic blobs
  radar_unet_synthetic_ts.pt  the same model exported as TorchScript
  not_a_checkpoint.pt         invalid file for negative tests

Run: cd /app/backend && python /app/tests/fixtures/make_carrada_fixtures.py
"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/app/backend")
from lib.radar_unet import RadarUNet, dice_bce_loss  # noqa: E402

OUT = Path(__file__).parent
rng = np.random.default_rng(7)


def blob_frame(size, centers):
    rows, cols = np.mgrid[0:size, 0:size]
    frame = rng.gamma(2.0, 0.05, (size, size))
    dense = []
    for r, c in centers:
        frame += 1.4 * np.exp(-(((rows - r) / 3.0) ** 2 + ((cols - c) / 4.0) ** 2) / 2)
        dense += [[int(r + dr), int(c + dc)] for dr in range(-2, 3) for dc in range(-3, 4)]
    return frame.astype(np.float32), dense


def make_zip():
    annotations = {}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for seq_index, sequence in enumerate(["2019-09-16-12-52-12", "2020-02-28-13-09-58"]):
            annotations[sequence] = {}
            for frame_index in range(4 if seq_index == 0 else 3):
                frame = f"{frame_index * 10 + 100:06d}"
                centers = [(60 + frame_index * 12, 90 + seq_index * 40)]
                if frame_index % 2 == 0:
                    centers.append((170 - frame_index * 6, 170))
                if seq_index == 1 and frame_index == 2:
                    centers = []  # frame with no annotated instances
                array, _ = blob_frame(256, centers)
                npy = io.BytesIO()
                np.save(npy, array)
                archive.writestr(f"Carrada/{sequence}/range_angle_numpy/{frame}.npy", npy.getvalue())
                frame_annotations = {}
                for instance_index, (r, c) in enumerate(centers):
                    dense = [[int(r + dr), int(c + dc)] for dr in range(-2, 3) for dc in range(-3, 4)]
                    frame_annotations[f"{1000 + seq_index * 10 + instance_index:06d}"] = {
                        "range_angle": {"sparse": [[int(r), int(c)]], "box": [[int(r - 2), int(c - 3)], [int(r + 2), int(c + 3)]], "dense": dense},
                        "range_doppler": {"sparse": [], "box": [], "dense": []},
                    }
                annotations[sequence][frame] = frame_annotations
        archive.writestr("Carrada/annotations_frame_oriented.json", json.dumps(annotations))
    (OUT / "carrada_layout_sample.zip").write_bytes(buffer.getvalue())


def train_checkpoint():
    torch.manual_seed(0)
    model = RadarUNet(base=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(160):
        inputs, targets = [], []
        for _ in range(8):
            centers = [(int(rng.integers(8, 56)), int(rng.integers(8, 56))) for _ in range(int(rng.integers(1, 3)))]
            frame, _ = blob_frame(64, centers)
            frame = (frame - frame.min()) / (frame.max() - frame.min())
            rows, cols = np.mgrid[0:64, 0:64]
            mask = np.zeros((64, 64), dtype=np.float32)
            for r, c in centers:
                mask[(np.abs(rows - r) <= 3) & (np.abs(cols - c) <= 4)] = 1
            inputs.append(frame)
            targets.append(mask)
        x = torch.tensor(np.array(inputs))[:, None]
        y = torch.tensor(np.array(targets))[:, None]
        optimizer.zero_grad()
        loss = dice_bce_loss(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()
    print(f"final synthetic loss {loss.item():.3f}")
    torch.save(model.state_dict(), OUT / "radar_unet_synthetic.pt")
    torch.jit.script(model).save(str(OUT / "radar_unet_synthetic_ts.pt"))
    (OUT / "not_a_checkpoint.pt").write_bytes(b"this is not a torch checkpoint")


if __name__ == "__main__":
    make_zip()
    train_checkpoint()
    print("fixtures written to", OUT)
