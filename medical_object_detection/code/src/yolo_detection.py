# ==================== Presented by: Reza Saadatyar (2026) ====================
"""YOLO11n training with official weights and shared evaluation predictions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import os
import shutil
import json
import torch
from core.checkpoint import experiment_signature
from core.checkpoint_paths import prepare_checkpoint_dir

import numpy as np
import pandas as pd

from detection_config import (checkpoint_directory, SIZE, SEED, EPOCHS, BATCHES, SCORE_FLOOR,
                              MAX_DETECTIONS, NMS_IOU, YOLO_WEIGHTS_URL)
from detection_data import download_file, read_image
from detection_evaluation import prediction
from detection_reporting import preview_boxes
from core.training_config import preview_indices

# ================= 01. YOLO Training and Runtime Checkpoint ==================
def fit_yolo(cache, device, *, options=None, train_rows=None, val_rows=None):
    """Native Ultralytics checkpoints: resume interrupted runs, not stripped weights."""
    cfg=dict(options or {})
    os.environ["WANDB_MODE"]="disabled"
    from ultralytics import YOLO, settings, __version__
    settings.update({"sync":False})
    gpu=str(device).startswith("cuda")
    runs = prepare_checkpoint_dir(Path(__file__).resolve().parents[2], cache / "runs", group="runs")
    args=dict(data=str(cache/"yolo_data.yaml"),epochs=EPOCHS["yolo11n"],imgsz=SIZE,
        batch=BATCHES["yolo11n"],device=str(device) if gpu else "cpu",seed=SEED,
        deterministic=True,workers=0,project=str(runs),name="yolo11n_refactored",
        exist_ok=True,patience=EPOCHS["yolo11n"],optimizer="AdamW",lr0=1e-3,weight_decay=1e-4,
        mosaic=0.,mixup=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.,degrees=0.,translate=0.,scale=0.,shear=0.,
        fliplr=0.,flipud=0.,plots=False,amp=False,verbose=True)
    overrides=cfg.get("native_kwargs",{})
    protected={"data","project","name","save_dir","exist_ok","resume","device","imgsz","task","model","split"}
    if protected&set(overrides):raise ValueError("Cannot override frozen YOLO data/run/grid settings.")
    args.update(overrides)
    sidecar=checkpoint_directory(cache)/"yolo11n_resume_signature.json"
    signature=experiment_signature(dict(args=args,version=__version__,train=train_rows,val=val_rows))
    resume = cfg.get("resume_training", False)
    if resume:
        if not sidecar.is_file():
            raise FileNotFoundError("No native YOLO run is recorded for resume.")
        run = json.loads(sidecar.read_text())
        if run["signature"] != signature:
            raise ValueError("YOLO resume configuration differs.")
        run_name = run.get("run_name", args["name"])
        if run_name != args["name"] and not (
                Path(run_name).name == run_name and run_name.startswith(f"{args['name']}-")):
            raise ValueError("Invalid local YOLO run name in the resume record.")
        last = runs / run_name / "weights" / "last.pt"
        if not last.is_file():
            raise FileNotFoundError("No interrupted native YOLO checkpoint.")
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state.get("optimizer") is None:
            raise ValueError("YOLO checkpoint is stripped/completed; native resume unavailable.")
        del state
        model = YOLO(str(last))
    else:
        weights = download_file(YOLO_WEIGHTS_URL, cache / "weights" / "yolo11n.pt")
        model = YOLO(str(weights))

    model.info(verbose=True)  # Native architecture and parameter summary.
    rows = val_rows if val_rows is not None else []
    indices = preview_indices(len(rows), count=cfg.get("preview_count", 0),
                              seed=cfg.get("preview_seed"))
    if indices and not args.get("save", True):
        raise ValueError("Enable native checkpoint saving to preview the first and last YOLO epochs.")
    for event, callback in cfg.get("native_callbacks", []):
        model.add_callback(event, callback)

    with TemporaryDirectory(prefix="yolo-previews-", dir=runs) as directory:
        first = Path(directory) / "epoch-1.pt"
        completed_epoch = None
        first_epoch = None

        def remember_endpoint(trainer):
            nonlocal completed_epoch, first_epoch
            completed_epoch = trainer.epoch + 1
            if first_epoch is None:
                first_epoch = completed_epoch
                shutil.copy2(trainer.last, first)

        if indices:
            model.add_callback("on_model_save", remember_endpoint)
        if resume:
            model.train(resume=True, device=args["device"])
        else:
            # An interruption before epoch one must never expose a previous run's last.pt.
            args["name"] = f"{args['name']}-{uuid4().hex}"
            tmp = sidecar.with_name(f".{sidecar.name}.{uuid4().hex}.tmp")
            try:
                tmp.write_text(json.dumps({"signature": signature, "run_name": args["name"]}))
                tmp.replace(sidecar)
            finally:
                tmp.unlink(missing_ok=True)
            model.train(**args)

        if indices and completed_epoch is not None:
            samples = [rows[index] for index in indices]
            endpoints = [(first_epoch, first)] if first.is_file() else []
            if completed_epoch != first_epoch:
                endpoints.append((completed_epoch, Path(model.trainer.last)))
            for epoch, checkpoint in endpoints:
                preview_model = YOLO(str(checkpoint))
                predictions = _predict_yolo(preview_model, cache, samples, device)
                for row, pred in zip(samples, predictions, strict=True):
                    preview_boxes(cache, row, pred, threshold=cfg.get("preview_threshold", .5),
                                  title=f"YOLO11n | Validation | epoch {epoch}",
                                  figsize=cfg.get("preview_figsize", (12, 4)))
                del preview_model
    best=Path(model.trainer.best)
    if not best.is_file():raise FileNotFoundError("YOLO did not produce selected best checkpoint.")
    destination=checkpoint_directory(cache)/"yolo11n.pt"
    tmp=destination.with_suffix(".tmp");shutil.copy2(best,tmp);tmp.replace(destination)
    history=pd.read_csv(Path(model.trainer.save_dir)/"results.csv")
    history.columns=history.columns.str.strip()
    return history

# =================== 02. Shared Evaluation Representation ====================
def score_yolo(cache, rows, device, corruption=None):
    from ultralytics import YOLO

    checkpoint = checkpoint_directory(cache) / "yolo11n.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError("Run Notebook 03 to create the YOLO checkpoint.")
    return _predict_yolo(YOLO(str(checkpoint)), cache, rows, device, corruption)


def _predict_yolo(model, cache, rows, device, corruption=None):
    records = []
    for row in rows:
        # PIL RGB input avoids the BGR convention used for NumPy arrays.
        image = read_image(cache, row, corruption)
        result = model.predict(source=image, imgsz=SIZE, conf=SCORE_FLOOR,
                               iou=NMS_IOU, max_det=MAX_DETECTIONS,
                               device=str(device),
                               verbose=False, save=False)[0]
        keep = result.boxes.cls.cpu().numpy() == 0
        records.append(prediction(row["image_id"],
                                  result.boxes.xyxy.cpu().numpy()[keep],
                                  result.boxes.conf.cpu().numpy()[keep]))
    return records

