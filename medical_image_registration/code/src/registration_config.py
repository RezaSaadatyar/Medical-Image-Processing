# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Fixed experiment settings and runtime-only storage."""

from pathlib import Path
import os
import sys
import random

import numpy as np

# ========================= 01. Experimental Protocol =========================
SEED = 17
SIZE_XYZ = (96, 96, 104)
MODELS = ("identity", "rigid", "affine", "bspline", "demons",
          "cnn_dense", "attention_dense", "cnn_svf")
SOURCE_URL = "https://zenodo.org/records/3835682/files/training.zip?download=1"
SOURCE_MD5 = "cd4ef606641b915603a8a0f6a4664a6c"
EPOCHS = 15
INTEGRATION_STEPS = 5
INVERSE_WEIGHT = 0.01
LR = 1e-4
SMOOTH_WEIGHT = 0.05
MAX_DISPLACEMENT = 12.0


def classical_settings():
    """Return a fresh copy of the shared four-stage optimizer settings."""
    return {
        "rigid": dict(iterations=100, learning_rate=1., shrink=[4, 2, 1], sigma=[2, 1, 0],
                      max_step_voxels=1.0),
        "affine": dict(iterations=100, learning_rate=1., shrink=[4, 2, 1], sigma=[2, 1, 0],
                       max_step_voxels=1.0),
        "bspline": dict(iterations=60, mesh=[4, 4, 4], shrink=[2, 1], sigma=[1, 0]),
        "demons": dict(iterations=60, sigma=1.5),
    }


def protocol():
    classical = classical_settings()
    return {"programme": "MIP05 V9 refactored", "seed": SEED, "size_xyz": list(SIZE_XYZ),
            "models": list(MODELS), "source": SOURCE_URL,
            "split": "case-group 70/15/15; official training archive only",
            "fixed": "expiration", "moving": "inspiration",
            "ct_clip": [-1000, 400], "epochs": EPOCHS, "lr": LR,
            "smooth_weight": SMOOTH_WEIGHT, "integration_steps": INTEGRATION_STEPS,
            "inverse_weight": INVERSE_WEIGHT, "max_displacement_voxels": MAX_DISPLACEMENT,
            "selection": "Validation mean lung Dice; model order breaks ties",
            "classical": {"rigid_iterations": classical["rigid"]["iterations"],
                          "affine_iterations": classical["affine"]["iterations"],
                          "bspline_iterations": classical["bspline"]["iterations"],
                          "bspline_mesh_xyz": classical["bspline"]["mesh"],
                          "demons_iterations": classical["demons"]["iterations"],
                          "demons_sigma": classical["demons"]["sigma"]}}

# ======================= 02. Runtime Storage and Seeds =======================
def checkpoint_directory(cache):
    """Use the study directory locally and the existing cache in Colab."""
    from core.checkpoint_paths import prepare_checkpoint_dir

    return prepare_checkpoint_dir(Path(__file__).resolve().parents[2], cache / "checkpoints_v9")


def cache_directory():
    default = Path("/content") if "google.colab" in sys.modules else Path.home() / ".cache"
    root = Path(os.environ.get("MEDICAL_IMAGE_CACHE", default / "medical_image_cache"))
    root = root / "learn2reg_lung_registration_refactored"
    for name in ("source", "prepared", "spatial_v9", "geometry_v9"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root

def seed_everything(seed=SEED):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

