"""Training section appended to lib/radar_unet.py by GET /api/radar/export-colab.

The architecture is not duplicated here: the export concatenates the real lib/radar_unet.py source with
this loop, so a checkpoint trained in Colab always matches what the web app loads.
"""

COLAB_TRAINING = '''

# ---------------------------------------------------------------------------
# Training on an extracted CARRADA folder (Google Colab / any CUDA machine)
# The checkpoint saved at the end loads directly in the RADAR-UNET web app.
# ---------------------------------------------------------------------------
import glob
import json
import os

import numpy as np
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader, Dataset

CARRADA_ROOT = "/content/Carrada"  # folder containing annotations_frame_oriented.json


def dense_mask(shape, frame_annotations):
    """Same rule as CARRADA AnnotationGenerator.get_mask: distance to an annotated point < 3 bins."""
    background = np.ones(shape)
    for instance in frame_annotations.values():
        for row, col in instance["range_angle"]["dense"]:
            background[row, col] = 0
    return (distance_transform_edt(background) < 3).astype(np.float32)


class CarradaRangeAngle(Dataset):
    def __init__(self, root, sequences=None):
        with open(os.path.join(root, "annotations_frame_oriented.json")) as handle:
            self.annotations = json.load(handle)
        self.items = []
        for sequence in sorted(self.annotations):
            if sequences and sequence not in sequences:
                continue
            for path in sorted(glob.glob(os.path.join(root, sequence, "range_angle_numpy", "*.npy"))):
                self.items.append((sequence, os.path.basename(path)[:-4], path))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        sequence, frame, path = self.items[index]
        array = np.load(path).astype(np.float32)
        array = (array - array.min()) / (array.max() - array.min() + 1e-8)  # same normalization as the web app
        mask = dense_mask(array.shape, self.annotations[sequence].get(frame, {}))
        return torch.from_numpy(array)[None], torch.from_numpy(mask)[None]


def train(epochs=10, batch_size=8, lr=1e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = DataLoader(CarradaRangeAngle(CARRADA_ROOT), batch_size=batch_size, shuffle=True, num_workers=2)
    model = RadarUNet(base=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for inputs, masks in loader:
            inputs, masks = inputs.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = dice_bce_loss(model(inputs), masks)
            loss.backward()
            optimizer.step()
            total += loss.item() * inputs.size(0)
        print(f"epoch {epoch + 1}: loss {total / len(loader.dataset):.4f}")
    torch.save(model.cpu().state_dict(), "radar_unet_carrada.pt")  # upload this file in the web app
    return model


if __name__ == "__main__":
    train()
'''
