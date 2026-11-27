# ==================== Presented by: Reza Saadatyar (2026) ====================
"""YOLO11n training with official weights and shared evaluation predictions."""

from pathlib import Path
import os
import shutil

import numpy as np
import pandas as pd

from detection_config import (SIZE, SEED, EPOCHS, BATCHES, SCORE_FLOOR,
                              MAX_DETECTIONS, NMS_IOU, YOLO_WEIGHTS_URL)
from detection_data import download_file, read_image
from detection_evaluation import prediction

# ================= 01. YOLO Training and Runtime Checkpoint ==================
def fit_yolo(cache, device):
    # Explicit local asset; no dataset or trained weight is copied into Git.
    os.environ["WANDB_MODE"] = "disabled"
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    weights = download_file(YOLO_WEIGHTS_URL, cache / "weights" / "yolo11n.pt")
    model = YOLO(str(weights))
    gpu = str(device).startswith("cuda")
    model.train(data=str(cache / "yolo_data.yaml"), epochs=EPOCHS["yolo11n"],
                imgsz=SIZE, batch=BATCHES["yolo11n"], device=0 if gpu else "cpu",
                seed=SEED, deterministic=True, workers=0, project=str(cache / "runs"),
                name="yolo11n", exist_ok=True, patience=EPOCHS["yolo11n"],
                optimizer="AdamW", lr0=1e-3, weight_decay=1e-4,
                mosaic=0., mixup=0., hsv_h=0., hsv_s=0., hsv_v=0.,
                degrees=0., translate=0., scale=0., shear=0.,
                fliplr=0., flipud=0., plots=False, amp=False,
                verbose=False)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise FileNotFoundError("YOLO did not produce the selected best checkpoint.")
    destination = cache / "checkpoints" / "yolo11n.pt"
    shutil.copy2(best, destination)
    history_path = Path(model.trainer.save_dir) / "results.csv"
    history = pd.read_csv(history_path)
    history.columns = history.columns.str.strip()
    return history

# =================== 02. Shared Evaluation Representation ====================
def score_yolo(cache, rows, device, corruption=None):
    from ultralytics import YOLO

    checkpoint = cache / "checkpoints" / "yolo11n.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError("Run Notebook 03 to create the YOLO checkpoint.")
    model = YOLO(str(checkpoint))
    records = []
    for row in rows:
        # PIL RGB input avoids the BGR convention used for NumPy arrays.
        image = read_image(cache, row, corruption)
        result = model.predict(source=image, imgsz=SIZE, conf=SCORE_FLOOR,
                               iou=NMS_IOU, max_det=MAX_DETECTIONS,
                               device=0 if str(device).startswith("cuda") else "cpu",
                               verbose=False, save=False)[0]
        keep = result.boxes.cls.cpu().numpy() == 0
        records.append(prediction(row["image_id"],
                                  result.boxes.xyxy.cpu().numpy()[keep],
                                  result.boxes.conf.cpu().numpy()[keep]))
    return records
