# ==================== Presented by: Reza Saadatyar (2026) ====================
"""YOLO11n training with official weights and shared evaluation predictions."""

from pathlib import Path
import os
import shutil
import json
import torch
from core.checkpoint import experiment_signature

import numpy as np
import pandas as pd

from detection_config import (SIZE, SEED, EPOCHS, BATCHES, SCORE_FLOOR,
                              MAX_DETECTIONS, NMS_IOU, YOLO_WEIGHTS_URL)
from detection_data import download_file, read_image
from detection_evaluation import prediction

# ================= 01. YOLO Training and Runtime Checkpoint ==================
def fit_yolo(cache, device, *, options=None, train_rows=None, val_rows=None):
    """Native Ultralytics checkpoints: resume interrupted runs, not stripped weights."""
    cfg=dict(options or {})
    os.environ["WANDB_MODE"]="disabled"
    from ultralytics import YOLO, settings, __version__
    settings.update({"sync":False})
    gpu=str(device).startswith("cuda")
    args=dict(data=str(cache/"yolo_data.yaml"),epochs=EPOCHS["yolo11n"],imgsz=SIZE,
        batch=BATCHES["yolo11n"],device=str(device) if gpu else "cpu",seed=SEED,
        deterministic=True,workers=0,project=str(cache/"runs"),name="yolo11n_refactored",
        exist_ok=True,patience=EPOCHS["yolo11n"],optimizer="AdamW",lr0=1e-3,weight_decay=1e-4,
        mosaic=0.,mixup=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.,degrees=0.,translate=0.,scale=0.,shear=0.,
        fliplr=0.,flipud=0.,plots=False,amp=False,verbose=True)
    overrides=cfg.get("native_kwargs",{})
    protected={"data","project","name","exist_ok","resume","device","imgsz","task","model","split"}
    if protected&set(overrides):raise ValueError("Cannot override frozen YOLO data/run/grid settings.")
    args.update(overrides)
    folder=cache/"runs"/args["name"]
    sidecar=cache/"checkpoints"/"yolo11n_resume_signature.json"
    signature=experiment_signature(dict(args=args,version=__version__,train=train_rows,val=val_rows))
    if cfg.get("resume_training",False):
        last=folder/"weights"/"last.pt"
        if not sidecar.exists() or json.loads(sidecar.read_text())["signature"]!=signature:
            raise ValueError("YOLO resume configuration differs.")
        if not last.is_file():raise FileNotFoundError("No interrupted native YOLO checkpoint.")
        state=torch.load(last,map_location="cpu",weights_only=False)
        if state.get("optimizer") is None:raise ValueError("YOLO checkpoint is stripped/completed; native resume unavailable.")
        del state
        model=YOLO(str(last))
        for event,callback in cfg.get("native_callbacks",[]):model.add_callback(event,callback)
        model.train(resume=True,device=args["device"])
    else:
        weights=download_file(YOLO_WEIGHTS_URL,cache/"weights"/"yolo11n.pt")
        model=YOLO(str(weights))
        tmp=sidecar.with_suffix(".tmp");tmp.write_text(json.dumps({"signature":signature}));tmp.replace(sidecar)
        for event,callback in cfg.get("native_callbacks",[]):model.add_callback(event,callback)
        model.train(**args)
    best=Path(model.trainer.best)
    if not best.is_file():raise FileNotFoundError("YOLO did not produce selected best checkpoint.")
    destination=cache/"checkpoints"/"yolo11n.pt"
    tmp=destination.with_suffix(".tmp");shutil.copy2(best,tmp);tmp.replace(destination)
    history=pd.read_csv(Path(model.trainer.save_dir)/"results.csv")
    history.columns=history.columns.str.strip()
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

