# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Tiled inference, paired reference errors, and a governed detection export."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image
import torch

from detection_config import checkpoint_directory, SIZE, SCORE_FLOOR, MAX_DETECTIONS, NMS_IOU
from detection_evaluation import box_iou, non_maximum_suppression, prediction, reconcile


# ====================== 01. Tiling and Coordinate Recovery ====================
def tile_bounds(width, height, tile=192, overlap=48):
    """Half-open xyxy windows; guarantee coverage, including the last edge."""
    if min(width, height, tile) <= 0 or not 0 <= overlap < tile:
        raise ValueError("Invalid tile size, overlap or image dimensions.")
    stride = tile-overlap
    def starts(length):
        last = max(0, length-tile)
        return sorted(set(range(0, last+1, stride)) | {last})
    return [(x, y, min(width, x+tile), min(height, y+tile))
            for y in starts(height) for x in starts(width)]


def merge_tiles(image_id, windows, records, nms_iou=NMS_IOU):
    """Invert each tile resize, clip to its support, merge by global NMS."""
    if len(windows) != len(records):
        raise ValueError("Every tile needs an inference record, even if empty.")
    boxes, scores = [], []
    for window, rec in zip(windows, records):
        x1, y1, x2, y2 = window
        b = np.asarray(rec["boxes"], float).reshape(-1, 4)
        s = np.asarray(rec["scores"], float).reshape(-1)
        if len(b) != len(s) or not np.isfinite(b).all() or not np.isfinite(s).all():
            raise ValueError("Invalid tile predictions.")
        b = np.clip(b, 0, SIZE)*[(x2-x1)/SIZE, (y2-y1)/SIZE,
                                 (x2-x1)/SIZE, (y2-y1)/SIZE]
        b += [x1, y1, x1, y1]
        valid = (b[:,2] > b[:,0]) & (b[:,3] > b[:,1]) & (s >= SCORE_FLOOR)
        boxes.extend(b[valid])
        scores.extend(s[valid])
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    scores = np.asarray(scores, float)
    keep = non_maximum_suppression(boxes, scores, nms_iou)
    return prediction(image_id, boxes[keep], scores[keep])


def make_image_predictor(name, cache, device):
    """Load one frozen detector; return its image-only inference callable."""
    if name == "hog_sliding":
        from classical_detection import restore_classical, sliding_windows, describe
        model = restore_classical(cache)
        windows = sliding_windows()
        def predict(image):
            scores = model.predict_proba(np.stack([describe(image,b) for b in windows]))[:,1]
            keep = non_maximum_suppression(windows, scores, NMS_IOU)
            return prediction(0, windows[keep], scores[keep])
        return predict
    if name == "yolo11n":
        from ultralytics import YOLO
        model = YOLO(str(checkpoint_directory(cache)/"yolo11n.pt"))
        def predict(image):
            result = model.predict(source=image, imgsz=SIZE, conf=SCORE_FLOOR,
                                   iou=NMS_IOU, max_det=MAX_DETECTIONS,
                                   device=str(device), verbose=False, save=False)[0]
            keep = result.boxes.cls.cpu().numpy() == 0
            return prediction(0, result.boxes.xyxy.cpu().numpy()[keep],
                              result.boxes.conf.cpu().numpy()[keep])
        return predict
    from neural_detection import restore_detector, detr_batch
    model, processor = restore_detector(name, cache, device)

    @torch.inference_mode()
    def predict(image):
        x = torch.from_numpy(np.array(image)).permute(2,0,1).float()/255
        if name == "detr":
            batch = detr_batch(processor, [x])
            out = model(**{k: v.to(device) for k, v in batch.items()})
            result = processor.post_process_object_detection(
                out, threshold=SCORE_FLOOR,
                target_sizes=torch.tensor([[SIZE,SIZE]], device=device))[0]
            return prediction(0, result["boxes"].cpu().numpy(),
                              result["scores"].cpu().numpy())
        out = model([x.to(device)])[0]
        foreground = 1 if name in {"faster_rcnn", "ssd300"} else 0
        keep = out["labels"] == foreground
        return prediction(0, out["boxes"][keep].cpu().numpy(),
                          out["scores"][keep].cpu().numpy())
    return predict


def score_frozen_detector(name, cache, rows, device, corruption=None):
    """Score one saved detector with its original input and prediction adapters."""
    if name == "hog_sliding":
        from classical_detection import predict_classical, restore_classical

        return predict_classical(restore_classical(cache), cache, rows, corruption=corruption)
    if name == "yolo11n":
        from yolo_detection import score_yolo

        return score_yolo(cache, rows, device, corruption=corruption)
    from neural_detection import score_detector

    return score_detector(name, cache, rows, device, corruption=corruption)


def score_tiled(name, cache, rows, device, tile=192, overlap=48):
    """Tile the prepared common grid, resize each crop, recover global boxes."""
    from detection_data import read_image
    predict = make_image_predictor(name, cache, device)
    windows = tile_bounds(SIZE, SIZE, tile, overlap)
    results = []
    for row in rows:
        image = read_image(cache, row)
        records = [predict(image.crop(w).resize((SIZE,SIZE), Image.Resampling.BILINEAR))
                   for w in windows]
        results.append(merge_tiles(row["image_id"], windows, records))
    del predict
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return results


# ======================= 02. Size and Paired Error Analysis ===================
def size_stratified(reference_table, grid_size=SIZE):
    """Sensitivity strata by fraction of the prepared image, not COCO sizes."""
    table = pd.DataFrame(reference_table).copy()
    fraction = table.area_px2 / grid_size**2
    table["size_stratum"] = pd.cut(fraction, [-np.inf,.01,.10,np.inf],
                                  labels=["small <=1%", "medium 1-10%", "large >10%"])
    summary = table.groupby("size_stratum", observed=False).agg(
        references=("detected","size"), matched=("detected","sum"),
        sensitivity=("detected","mean"),
        mean_matched_centre_error_px=("centre_error_px","mean"),
        median_matched_centre_error_px=("centre_error_px","median"))
    return summary.reset_index()


def paired_group_bootstrap(rows, baseline, alternative, thresholds,
                           draws=1000, seed=17):
    """Paired exact-image-group bootstrap, conditional on the fitted pipelines."""
    from detection_evaluation import match_image
    a = {p["image_id"]: p for p in reconcile(rows, baseline)}
    b = {p["image_id"]: p for p in reconcile(rows, alternative)}
    records = []
    for row in rows:
        tpa, fpa, fna = match_image(row["boxes"], a[row["image_id"]], thresholds[0])
        tpb, fpb, fnb = match_image(row["boxes"], b[row["image_id"]], thresholds[1])
        records.append([row["exact_group"], 1, tpa, fpa, fna, tpb, fpb, fnb])
    columns = ["group","images","tp_a","fp_a","fn_a","tp_b","fp_b","fn_b"]
    groups = pd.DataFrame(records, columns=columns).groupby("group").sum().to_numpy(float)
    def delta(values):
        n, ta, fa, na, tb, fb, nb = values.sum(0)
        return np.array([tb/(tb+nb)-ta/(ta+na) if ta+na and tb+nb else np.nan,
                         (fb-fa)/n])
    observed = delta(groups)
    rng = np.random.default_rng(seed)
    samples = np.stack([delta(groups[rng.integers(0,len(groups),len(groups))])
                        for _ in range(draws)]) if len(groups)>1 else np.empty((0,2))
    result = []
    for k, name in enumerate(("reference_sensitivity", "fp_per_image")):
        valid = samples[:,k][np.isfinite(samples[:,k])]
        lo, hi = np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
        result.append({"metric": name, "difference_alternative_minus_baseline": observed[k],
                       "lower_95": lo, "upper_95": hi, "groups": len(groups),
                       "valid_draws": len(valid), "resampling_unit": "exact_RGB_group"})
    return pd.DataFrame(result)


def prediction_stability(box, score, other, min_iou=.5):
    """Compare one clean box to the best-overlap transformed-view prediction."""
    ious = box_iou(box, other["boxes"])
    if not len(ious):
        return {"best_iou": 0., "matched": False, "absolute_score_change": None}
    j = int(ious.argmax())
    return {"best_iou": float(ious[j]), "matched": bool(ious[j] >= min_iou),
            "absolute_score_change": float(abs(score-other["scores"][j]))
            if ious[j] >= min_iou else None}


# ========================= 03. Governed Export ================================
def write_detection_export(path, rows, predictions, thresholds, metadata, views=None):
    """Versioned image-level records; include empty prediction sets and geometry.

    Raw scores and cross-view stability are descriptive, not calibrated
    uncertainty. No patient identifier or unavailable timestamp is invented.
    """
    views = views or {}
    by_model = {name: {p["image_id"]: p for p in reconcile(rows, pred)}
                for name,pred in predictions.items()}
    lookup = {name: {p["image_id"]: p for p in reconcile(rows, pred)}
              for name,pred in views.items()}
    records = []
    for name, model in by_model.items():
        for row in rows:
            pred = model[row["image_id"]]
            detections = []
            for box, score in zip(pred["boxes"], pred["scores"]):
                original = np.asarray(box)*[row["width"]/SIZE,row["height"]/SIZE,
                                            row["width"]/SIZE,row["height"]/SIZE]
                stability = {condition: prediction_stability(box,score,other[row["image_id"]])
                             for condition,other in lookup.items()} if name == metadata["primary"] else {}
                detections.append({"box_xyxy_original": original.tolist(),
                                   "box_xyxy_prepared": box, "class": "polyp",
                                   "confidence": score, "confidence_kind": "raw_ranking_score",
                                   "at_frozen_operating_threshold": score >= thresholds[name],
                                   "uncertainty": {"kind": "cross_view_stability" if stability else "unavailable",
                                                   "calibrated": False, "views": stability}})
            records.append({"source_image_id": row["source_id"], "image_id": row["image_id"],
                            "split": row["split"], "model_id": name,
                            "image_shape_hw": [row["height"],row["width"]],
                            "coordinate_frame": "original_pixel_edges_xyxy",
                            "units": "pixel", "patient_id": None, "study_id": None,
                            "acquisition_time": None, "available_at": None,
                            "annotation_source": row["annotation_source"],
                            "annotation_completeness": row["annotation_completeness"],
                            "observed_or_estimated": "estimated", "detections": detections})
    document = {"schema_version": "MIP04-detection-export-1", "provenance": metadata,
                "thresholds": thresholds, "records": records}
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(document, allow_nan=False, separators=(",",":")), encoding="utf-8")
    temp.replace(path)
    return len(records)

