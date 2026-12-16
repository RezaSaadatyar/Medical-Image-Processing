# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Single definition of the experimental protocol."""

from pathlib import Path
import os
import sys

from joblib import cpu_count

# ====================== 01. Dataset and Model Settings =======================
SEED = 17
SOURCE_SIZE = 64
N_CLASSES = 9
CLASSICAL_ORDER = ("class_prior", "hog_colour_logistic", "extended_logistic", "linear_svm", "random_forest", "xgboost")
CNN_ORDER = ("small_cnn", "small_cnn_weighted")
TRANSFER_ORDER = ("resnet18", "resnet18_frozen", "densenet121", "efficientnet_b0")
ENCODER_ORDER = ("vit_b16", "dinov2_small", "vit_cnn_moments", "vit_b16_lowlabels", "vit_cnn")
MODEL_ORDER = CLASSICAL_ORDER + CNN_ORDER + TRANSFER_ORDER + ENCODER_ORDER
DINO_ID = "facebook/dinov2-small"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
SPLIT_POLICY = "exact_groups_preserve_rows_test_priority"
CLASSICAL_SETTINGS = {"split_policy": SPLIT_POLICY, "alpha": 0.0001, "max_iter": 40, "tol": 1e-4,
                      "hog_orientations": 9, "colour_bins": 16}
SETTINGS = {
    "small_cnn": {"epochs": 8, "lr": 0.001, "batch": 128, "size": 64},
    "small_cnn_weighted": {"epochs": 8, "lr": 0.001, "batch": 128, "size": 64},
    "resnet18_frozen": {"epochs": 6, "lr": 0.0001, "batch": 64, "size": 64},
    "densenet121": {"epochs": 6, "lr": 0.0001, "batch": 64, "size": 64},
    "efficientnet_b0": {"epochs": 6, "lr": 0.0001, "batch": 64, "size": 64},
    "vit_cnn": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
    "vit_cnn_moments": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
    "vit_b16_lowlabels": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
    "resnet18": {"epochs": 6, "lr": 0.0001, "batch": 64, "size": 64},
    "vit_b16": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
    "dinov2_small": {"epochs": 12, "lr": 0.001, "batch": 256, "size": 224},
}
WEIGHT_DECAY = 1e-4
FEATURE_BATCH = 32
LOW_LABEL_FRACTION = 0.25

# ============================ 02. Runtime Storage ============================
def classical_workers():
    """Bound CPU parallelism to the available runtime resources."""
    return max(1, min(4, cpu_count()))


def cache_paths():
    """Keep data in the cache and local checkpoints beside the project output."""
    from core.checkpoint_paths import prepare_checkpoint_dir

    is_colab = "google.colab" in sys.modules
    default = Path("/content") if is_colab else Path.home() / ".cache"
    base = Path(os.environ.get("MEDICAL_IMAGE_CACHE", default / "medical_image_cache"))
    raw = base / "pathmnist"
    raw.mkdir(parents=True, exist_ok=True)
    checkpoints = prepare_checkpoint_dir(
        Path(__file__).resolve().parents[2], base / "classification_v9_checkpoints"
    )
    return raw, checkpoints

def recipe(name):
    return {"model": name, "seed": SEED, "source_size": SOURCE_SIZE,
            "weight_decay": WEIGHT_DECAY, "split_policy": SPLIT_POLICY, **SETTINGS.get(name, {}),
            **({"encoder_revision": DINO_REVISION} if name == "dinov2_small" else {}),
            **({"label_fraction": LOW_LABEL_FRACTION} if name == "vit_b16_lowlabels" else {}),
            **({"cnn": "small_cnn", "descriptor": "hu7_glcm6_l2"} if name == "vit_cnn_moments" else {}),
            **({"cnn": "small_cnn", "descriptor": "vit_cnn_l2"} if name == "vit_cnn" else {})}
