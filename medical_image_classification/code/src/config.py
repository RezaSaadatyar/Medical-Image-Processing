# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Single definition of the experimental protocol."""

from pathlib import Path
import os

# ====================== 01. Dataset and Model Settings =======================
SEED = 17
SOURCE_SIZE = 64
N_CLASSES = 9
MODEL_ORDER = ("class_prior", "hog_colour_logistic", "small_cnn", "resnet18", "vit_b16", "dinov2_small")
DINO_ID = "facebook/dinov2-small"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
CLASSICAL_SETTINGS = {"alpha": 0.0001, "max_iter": 40, "tol": 1e-4,
                      "hog_orientations": 9, "colour_bins": 16}
SETTINGS = {
    "small_cnn": {"epochs": 8, "lr": 0.001, "batch": 128, "size": 64},
    "resnet18": {"epochs": 6, "lr": 0.0001, "batch": 64, "size": 64},
    "vit_b16": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
    "dinov2_small": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
}
WEIGHT_DECAY = 1e-4
FEATURE_BATCH = 32

# ============================ 02. Runtime Storage ============================
def cache_paths():
    """Data and weights stay in Colab, outside Git; override for durable storage."""
    base = Path(os.environ.get("MEDICAL_IMAGE_CACHE", "/content/medical_image_cache"))
    raw = base / "pathmnist"
    checkpoints = base / "classification_checkpoints"
    for path in (raw, checkpoints):
        path.mkdir(parents=True, exist_ok=True)
    return raw, checkpoints

def recipe(name):
    return {"model": name, "seed": SEED, "source_size": SOURCE_SIZE,
            "weight_decay": WEIGHT_DECAY, **SETTINGS.get(name, {}),
            **({"encoder_revision": DINO_REVISION} if name == "dinov2_small" else {})}
