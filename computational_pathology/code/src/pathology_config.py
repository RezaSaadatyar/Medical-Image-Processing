# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Prespecified source, hospital partition and runtime settings."""

import os
import sys
from pathlib import Path
import random

import numpy as np

# ========================= 01. Experimental Protocol =========================
SEED = 17
SOURCE_REPO = "pangwei/wilds-camelyon17"
SOURCE_FILE = "camelyon17_v1.0.tar.gz"
SOURCE_REVISION = "5d5e3db90a8482071fe61e01a0cf12df3e1c7b4a"
BAG_SIZE = 8
BAG_PAIRS = 12
SIZE = 96
EPOCHS = 12
PATCH_MODELS = ("od_logistic","resnet18_raw","resnet18_stain","cnn_patch")
BAG_MODELS = ("mean_mil","max_mil","gated_mil","attention_mil")
def protocol():
    return {"source": SOURCE_REPO, "revision": SOURCE_REVISION,
            "archive": SOURCE_FILE, "seed": SEED, "bag_size": BAG_SIZE,
            "bag_pairs_per_slide_max": BAG_PAIRS, "size": SIZE,
            "hospital_split": {"train":[0,3,4],"val":[1],"test":[2]},
            "target": "any positive central-region tile in constructed bag",
            "patch_models": list(PATCH_MODELS), "bag_models": list(BAG_MODELS),
            "epochs": EPOCHS, "selection": "Validation average precision",
            "decision": "Validation F1 on fixed threshold grid"}

# ======================== 02. Runtime Cache and Seeds ========================
def checkpoint_directory(cache):
    """Use the study directory locally and the existing cache in Colab."""
    from core.checkpoint_paths import prepare_checkpoint_dir

    return prepare_checkpoint_dir(Path(__file__).resolve().parents[2], cache / "checkpoints")


def cache_directory():
    default = Path("/content") if "google.colab" in sys.modules else Path.home() / ".cache"
    root = Path(os.environ.get("MEDICAL_IMAGE_CACHE", default / "medical_image_cache"))
    root = root/"camelyon17_pathology"
    for name in ("source","patches","features"):
        (root/name).mkdir(parents=True,exist_ok=True)
    return root

def seed_everything():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
