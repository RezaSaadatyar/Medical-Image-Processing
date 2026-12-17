# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared protocol and runtime-only storage."""

from pathlib import Path
import os
import sys
import random

import numpy as np
import torch

# ========================== 01. Study Configuration ==========================
SEED = 17
SIZE = 384
MODELS = ("hog_sliding", "faster_rcnn", "ssd300", "retinanet", "yolo11n", "detr")
SCORE_FLOOR = 0.001
MAX_DETECTIONS = 100
NMS_IOU = 0.5
EPOCHS = {"ssd300": 6, "faster_rcnn": 6, "retinanet": 6, "yolo11n": 10, "detr": 6}
BATCHES = {"ssd300": 1, "faster_rcnn": 2, "retinanet": 2, "detr": 2, "yolo11n": 8}
LR = {"ssd300": 1e-4, "faster_rcnn": 1e-4, "retinanet": 1e-4, "detr": 1e-5}
DETR_ID = "facebook/detr-resnet-50"
SOURCE_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
SOURCE_PAGE = "https://datasets.simula.no/kvasir-seg/"
YOLO_WEIGHTS_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
)

# ========================== 02. Runtime Environment ==========================
def checkpoint_directory(cache):
    """Use the study directory locally and the existing cache in Colab."""
    from core.checkpoint_paths import prepare_checkpoint_dir

    return prepare_checkpoint_dir(Path(__file__).resolve().parents[2], cache / "checkpoints")


def cache_directory():
    default = Path("/content") if "google.colab" in sys.modules else Path.home() / ".cache"
    base = Path(os.environ.get("MEDICAL_IMAGE_CACHE", default / "medical_image_cache"))
    root = base / "kvasir_seg_detection_refactored"
    for name in ("images", "weights"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def protocol():
    return {"schema": "MIP04-V9-2D-2", "target_source": "official_supplied_boxes",
            "seed": SEED, "size": SIZE, "models": list(MODELS),
            "score_floor": SCORE_FLOOR, "max_detections": MAX_DETECTIONS,
            "nms_iou": NMS_IOU, "epochs": EPOCHS, "batches": BATCHES, "lr": LR,
            "source_url": SOURCE_URL,
            "split": "exact-RGB-grouped 70/15/15 image partition",
            "selection": "validation COCO AP50:95; model order breaks ties"}

