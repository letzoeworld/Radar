"""Build the downloadable training script and Google Colab notebook from the real sources.

Both are generated from lib/radar_unet.py (the exact architecture the app's inference loads) and
lib/colab_training.py, so the training code can never drift from the served model.
Run `python -m lib.colab_notebook` from backend/ to refresh the static copies in /app/training/.
"""

import json
from pathlib import Path

from lib.colab_training import COLAB_TRAINING

ARCHITECTURE_PATH = Path(__file__).parent / "radar_unet.py"
SCRIPT_NAME = "radar_unet_carrada.py"
NOTEBOOK_NAME = "radar_unet_carrada.ipynb"

SETUP_CELL = """# Colab setup: GPU runtime recommended (Runtime > Change runtime type > GPU).
# Option A: upload a zip of an extracted CARRADA subset (keeps the official folder layout).
# Option B: mount Google Drive where you extracted Carrada.tar.gz.
import os
if not os.path.isdir("/content/Carrada"):
    try:
        from google.colab import files  # noqa: F401
        uploaded = files.upload()  # choose e.g. carrada_subset.zip
        for name in uploaded:
            if name.endswith(".zip"):
                os.system(f"unzip -q -o '{name}' -d /content")
    except ImportError:
        print("Not running in Colab: pass --root to main([...]) instead")
print("Carrada folder present:", os.path.isdir("/content/Carrada"))"""


def build_script() -> str:
    return ARCHITECTURE_PATH.read_text() + COLAB_TRAINING


def _cell(kind: str, source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    cell = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def build_notebook() -> dict:
    cells = [
        _cell("markdown", "# RADAR-UNET: vehicle detection on CARRADA Range-Angle radar data\n"
              "Python · PyTorch · Google Colab. Pipeline: radar preprocessing → ground-truth annotation extraction → "
              "U-Net training with BCE + Dice loss → vehicle-region segmentation → precision / recall / F1 / IoU evaluation → "
              "connected-component localization. The saved checkpoint loads in the RADAR-UNET web app."),
        _cell("code", SETUP_CELL),
        _cell("markdown", "## 0. Model: RadarUNet\nThe same module the web app uses for inference (3-level encoder/decoder with skip connections, sigmoid head)."),
        _cell("code", ARCHITECTURE_PATH.read_text().split('"""', 2)[-1]),
    ]
    for chunk in COLAB_TRAINING.split("# %%")[1:]:
        if chunk.startswith(" [markdown]"):
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in chunk[len(" [markdown]"):].strip("\n").splitlines())
            cells.append(_cell("markdown", text))
        else:
            cells.append(_cell("code", chunk.replace('if __name__ == "__main__":\n    import sys\n\n    main([] if "ipykernel" in sys.modules else None)  # in Colab, edit the defaults above or call main([...])', 'model, report = main(["--root", "/content/Carrada", "--epochs", "20"])')))
    return {
        "cells": cells,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "training"
    out.mkdir(exist_ok=True)
    (out / SCRIPT_NAME).write_text(build_script())
    (out / NOTEBOOK_NAME).write_text(json.dumps(build_notebook(), indent=1))
    print("wrote", out / SCRIPT_NAME, "and", out / NOTEBOOK_NAME)
