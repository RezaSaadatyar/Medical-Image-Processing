# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Prespecified study settings and Colab-only cache."""

from pathlib import Path
import os
import random

import numpy as np

# ========================= 01. Experimental Settings =========================
SEED = 17
SOURCE_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar"
SOURCE_MD5 = "410d4a301da4e5b2f6f86ec3ddba524e"
SHAPE_XYZ = (128,128,96)
PATCH = (64,64,64)
MODELS = ("unet_2d","unet_25d","unet_3d","unetr_3d")
EPOCHS = 12
LR = 1e-3
SLICES_PER_CASE = 24
PATCHES_PER_CASE = 4

def protocol():
    return {"source": SOURCE_URL, "md5": SOURCE_MD5, "seed": SEED,
            "split": "exact-image-grouped labelled volume 70/15/15",
            "shape_xyz": list(SHAPE_XYZ), "patch_zyx": list(PATCH),
            "clip_hu": [-150,250], "models": list(MODELS),
            "epochs": EPOCHS, "lr": LR, "slices_per_case": SLICES_PER_CASE,
            "patches_per_case": PATCHES_PER_CASE,
            "selection": "Validation mean native-grid Dice; first epoch and model order tie breaks",
            "inference": "argmax; 3D overlapping windows 0.5; native nearest neighbour"}

# ================== 02. Runtime Storage and Reproducibility ==================
def cache_directory():
    root = Path(os.environ.get("MEDICAL_IMAGE_CACHE","/content/medical_image_cache"))
    root = root / "msd_spleen_volumetric"
    for name in ("source","prepared","checkpoints"):
        (root/name).mkdir(parents=True,exist_ok=True)
    return root

def seed_everything():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
