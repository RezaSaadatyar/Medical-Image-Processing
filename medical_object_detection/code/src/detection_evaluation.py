# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Shared box metrics, COCO AP and lesion-level FROC-style evaluation."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from uuid import uuid4
from warnings import warn

import numpy as np
import pandas as pd

from detection_config import SIZE, SCORE_FLOOR, MAX_DETECTIONS
from core.checkpoint import checkpoint_digest

# ================= 01. Box Geometry and Prediction Alignment =================
def box_iou(box, boxes):
    a = np.asarray(box, float)
    b = np.asarray(boxes, float).reshape(-1, 4)
    intersection = np.maximum(np.minimum(a[2:], b[:, 2:]) -
                              np.maximum(a[:2], b[:, :2]), 0).prod(1)
    union = np.prod(a[2:]-a[:2]) + np.prod(b[:, 2:]-b[:, :2], axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)

def non_maximum_suppression(boxes, scores, threshold=.5):
    boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order) and len(keep) < MAX_DETECTIONS:
        i = order[0]
        keep.append(int(i))
        order = order[1:][box_iou(boxes[i], boxes[order[1:]]) <= threshold]
    return keep

def prediction(image_id, boxes, scores):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(boxes) != len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid box or score array.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Confidence must lie in [0,1].")
    # Clip predicted boxes to the evaluation grid, not source annotations.
    boxes = np.clip(boxes, 0, SIZE)
    keep = (scores >= SCORE_FLOOR) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[keep], scores[keep]
    order = np.argsort(-scores, kind="stable")[:MAX_DETECTIONS]
    return {"image_id": int(image_id), "boxes": boxes[order].tolist(),
            "scores": scores[order].tolist()}

def reconcile(rows, predictions):
    expected = {int(r["image_id"]) for r in rows}
    ids = [int(r["image_id"]) for r in predictions]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Predictions must include every image once, even if empty.")
    return [prediction(r["image_id"], r["boxes"], r["scores"]) for r in predictions]

def _write_atomic(path, contents):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(contents)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_predictions(path, rows, predictions, *, checkpoint=None, metrics=None, metric_threshold=.5, inference=None):
    """Write aligned predictions and optionally record the fitted weights that produced them."""
    path = Path(path)
    data = reconcile(rows, predictions)
    contents = json.dumps(data, separators=(",", ":")).encode("utf-8")
    if checkpoint is not None:
        with Path(checkpoint).open("rb") as stream:
            provenance = {
                "predictions_sha256": sha256(contents).hexdigest(),
                "checkpoint_sha256": checkpoint_digest(stream),
            }
        if metrics is not None:
            provenance["development_metrics"] = list(metrics)
            provenance["development_threshold"] = float(metric_threshold)
        if inference is not None:
            provenance["inference"] = inference
        # If the write is interrupted, a stale prediction table fails the digest check.
        _write_atomic(path.with_suffix(".checkpoint.json"), json.dumps(provenance).encode("utf-8"))
    _write_atomic(path, contents)

def load_predictions(path, rows, *, checkpoint=None, inference=None):
    """Verify fit provenance when available, then check the Validation image identities."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Run the producing stage: {path}")
    contents = path.read_bytes()
    if checkpoint is not None:
        provenance_path = path.with_suffix(".checkpoint.json")
        if provenance_path.is_file():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            if inference is not None and provenance.get("inference") != inference:
                raise ValueError("Prediction inference settings differ from the current run.")
            with Path(checkpoint).open("rb") as stream:
                if (sha256(contents).hexdigest() != provenance["predictions_sha256"]
                        or checkpoint_digest(stream) != provenance["checkpoint_sha256"]):
                    raise ValueError(f"Validation predictions and fitted weights differ for {path.name}. "
                                     "Restore a matching pair or rerun the producing stage.")
        else:
            raise ValueError(f"No fit provenance for {path.name}. Rerun its producer.")
    return reconcile(rows, json.loads(contents))

# ======================= 02. Official COCO Evaluation ========================
def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2-x1, y2-y1]

def coco_metrics(rows, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    preds = reconcile(rows, predictions)
    gt = COCO()
    annotations = []
    for row in rows:
        for box in row["boxes"]:
            b = xywh(box)
            annotations.append({"id": len(annotations)+1, "image_id": row["image_id"],
                                "category_id": 1, "bbox": b, "area": b[2]*b[3],
                                "iscrowd": 0})
    gt.dataset = {"info": {}, "licenses": [],
                  "images": [{"id": r["image_id"], "height": SIZE, "width": SIZE}
                             for r in rows],
                  "annotations": annotations, "categories": [{"id": 1, "name": "polyp"}]}
    detections = [{"image_id": p["image_id"], "category_id": 1,
                   "bbox": xywh(b), "score": s}
                  for p in preds for b, s in zip(p["boxes"], p["scores"])]
    if not annotations:
        raise ValueError("No reference boxes for evaluation.")
    if not detections:
        return {"ap_50_95": 0., "ap50": 0., "ap75": 0., "ar100": 0.}
    with redirect_stdout(StringIO()):
        gt.createIndex()
        dt = gt.loadRes(detections)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = sorted(r["image_id"] for r in rows)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {name: float(ev.stats[i]) if ev.stats[i] >= 0 else np.nan
            for name, i in (("ap_50_95", 0), ("ap50", 1), ("ap75", 2), ("ar100", 8))}

# ===================== 03. One-to-One Matching and FROC ======================
def match_image(reference, pred, threshold, iou_threshold=.5):
    gt = np.asarray(reference, float).reshape(-1, 4)
    used = set()
    tp, fp = 0, 0
    for box, score in zip(pred["boxes"], pred["scores"]):
        if score < threshold:
            continue
        ious = box_iou(box, gt)
        eligible = [i for i in np.argsort(-ious, kind="stable")
                    if i not in used and ious[i] >= iou_threshold]
        if eligible:
            used.add(int(eligible[0]))
            tp += 1
        else:
            fp += 1
    return tp, fp, len(gt)-tp

def froc_curve(rows, predictions, thresholds=None):
    preds = {p["image_id"]: p for p in reconcile(rows, predictions)}
    if thresholds is None:
        thresholds = [1.000001, .95, .9, .8, .7, .6, .5, .4, .3, .2, .1, .05, .01, .001]
    records = []
    for threshold in thresholds:
        tp, fp, fn = np.sum([match_image(r["boxes"], preds[r["image_id"]],
                                          threshold) for r in rows], axis=0)
        records.append({"threshold": threshold, "tp": int(tp), "fp": int(fp),
                        "fn": int(fn), "sensitivity": tp/(tp+fn) if tp+fn else np.nan,
                        "precision": tp/(tp+fp) if tp+fp else np.nan,
                        "fp_per_image": fp/len(rows)})
    return pd.DataFrame(records)

def select_operating_threshold(rows, predictions):
    """Fixed grid; maximise lesion F1 on Validation, favour higher score on ties."""
    table = froc_curve(rows, predictions)
    table["f1"] = 2*table.tp / (2*table.tp+table.fp+table.fn)
    return float(table.sort_values(["f1", "threshold"],
                                  ascending=[False, False]).threshold.iloc[0])

