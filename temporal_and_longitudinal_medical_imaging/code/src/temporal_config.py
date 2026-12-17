# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared experimental protocol and runtime storage."""

import os
import sys
from pathlib import Path
import random

import numpy as np

# ============================ 01. Fixed Protocol =============================
SEED = 17
FRAMES = 16
SIZE = 96
EPOCHS = 12
BATCH = 8
LR = 0.001
MODELS = ("train_mean", "single_frame", "mean_pool", "cnn_gru", "cnn_lstm",
          "cnn_tcn", "cnn_attention", "cnn_3d")
SOURCE = ("https://humanheart-project.creatis.insa-lyon.fr/database/"
          "api/v1/collection/6373703d73e9f0047faa1bc8/download")

def protocol():
    return {"source": SOURCE, "view": "4CH", "frames": FRAMES, "size": SIZE,
            "temporal_order": "source order, no phase metadata in model",
            "split": "official patient subgroup files", "seed": SEED,
            "models": list(MODELS), "epochs": EPOCHS, "batch": BATCH, "lr": LR,
            "loss": "smooth L1 on EF/100", "selection": "minimum validation MAE",
            "target": "reference EF percentage points"}

# ======================== 02. Runtime Cache and Seeds ========================
def checkpoint_directory(cache):
    """Use the study directory locally and the existing cache in Colab."""
    from core.checkpoint_paths import prepare_checkpoint_dir

    return prepare_checkpoint_dir(Path(__file__).resolve().parents[2], cache / "checkpoints")


def cache_directory():
    default = Path("/content") if "google.colab" in sys.modules else Path.home() / ".cache"
    root = Path(os.environ.get("MEDICAL_IMAGE_CACHE", default / "medical_image_cache"))
    root = root / "camus_temporal_refactored"
    for name in ("source", "prepared"):
        (root/name).mkdir(parents=True, exist_ok=True)
    return root

def seed_everything():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

